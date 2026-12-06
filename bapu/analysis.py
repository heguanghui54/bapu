"""Run the official models locally and normalize their outputs into a score."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from bapu.audio import AudioError, decode
from bapu.models import ANALYSIS_MODELS, selected_models, valid
from bapu.score import Candidate, Note, Score, infer_key, make_grid, quantize, select_melody

MODEL_RATE = 22050
FFT_HOP = 256
WINDOW = 2 * MODEL_RATE - FFT_HOP
OVERLAP_FRAMES = 30
CHUNK = WINDOW - OVERLAP_FRAMES * FFT_HOP


def pitch_candidates(audio: np.ndarray, path: str, report) -> list[Candidate]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    buffered = np.pad(audio, (OVERLAP_FRAMES * FFT_HOP // 2, WINDOW))
    frames, onsets = [], []
    for index, start in enumerate(range(0, len(audio) + OVERLAP_FRAMES * FFT_HOP // 2, CHUNK)):
        window = buffered[start:start + WINDOW].reshape(1, WINDOW, 1)
        note, onset = session.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": window},
        )
        half = OVERLAP_FRAMES // 2
        frames.append(note[0, half:-half])
        onsets.append(onset[0, half:-half])
        report(12 + round(46 * start / max(len(audio), start, 1)), f"提取音符候选 · 片段 {index + 1}")

    note_frames = np.concatenate(frames)
    onset_frames = np.concatenate(onsets)
    frames_per_chunk = len(frames[0])
    duration = len(audio) / MODEL_RATE

    def timestamp(frame: int) -> float:
        chunk_index, local_frame = divmod(frame, frames_per_chunk)
        return min(duration, (chunk_index * CHUNK + local_frame * FFT_HOP) / MODEL_RATE)

    candidates = []
    for pitch, (energy, onset) in enumerate(zip(note_frames.T, onset_frames.T), start=21):
        active = energy >= 0.30
        edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
        peaks = np.flatnonzero(
            (onset >= 0.50) & (onset > np.r_[0, onset[:-1]]) & (onset >= np.r_[onset[1:], 0])
        )
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start < 6:
                continue
            splits = [int(start)]
            for peak in peaks[np.searchsorted(peaks, start):np.searchsorted(peaks, end)]:
                if peak - splits[-1] >= 8 and end - peak >= 6:
                    splits.append(int(peak))
            for a, b in zip(splits, [*splits[1:], int(end)]):
                begin, finish = timestamp(a), timestamp(b)
                if finish - begin >= 0.06:
                    confidence = float(energy[a:b].mean())
                    candidates.append(Candidate(pitch, begin, finish, confidence))
    return candidates


def resample_mono(path: Path) -> np.ndarray:
    import soxr

    pcm, rate = decode(path)
    mono = pcm.mean(axis=1)
    # Use the strongest channel when a phase-inverted stereo mix cancels in mono.
    if np.max(np.abs(mono)) < np.max(np.abs(pcm)) * 0.05:
        mono = pcm[:, np.argmax(np.max(np.abs(pcm), axis=0))]
    return np.asarray(soxr.resample(mono, rate, MODEL_RATE), dtype=np.float32)


def clean_stem_candidates(candidates, stem, mix):
    def rms(audio):
        return float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0

    window = MODEL_RATE // 10
    level = np.percentile([rms(stem[first:first + window]) for first in range(0, len(stem), window)], 80)
    result = []
    for candidate in candidates:
        segment = slice(round(candidate.start_s * MODEL_RATE), round(candidate.end_s * MODEL_RATE))
        stem_level = rms(stem[segment])
        if stem_level >= 0.025 * level and (stem_level >= 0.10 * level or stem_level >= 0.10 * rms(mix[segment])):
            result.append(candidate)
    return result


def continuous_at(audio: np.ndarray, seconds: float) -> bool:
    frame = round(0.01 * MODEL_RATE)
    center = round(seconds * MODEL_RATE)
    first, last = center - 8 * frame, center + 8 * frame
    if first < 0 or last > len(audio):
        return False
    windows = audio[first:last].reshape(16, frame)
    envelope = np.sqrt(np.mean(windows ** 2, axis=1))
    before = float(np.median(envelope[:5]))
    after = float(np.median(envelope[-5:]))
    boundary = envelope[5:11]
    # A pause, a new rise or a short attack can indicate a real same-pitch repetition.
    return (min(before, after) > 1e-4
            and np.min(boundary) >= 0.65 * min(before, after)
            and after <= 1.65 * before
            and np.max(boundary) <= 1.75 * max(before, after))


def join_sustained_notes(notes: list[Note], audio: np.ndarray) -> list[Note]:
    joined = []
    for note in notes:
        if joined:
            previous = joined[-1]
            if (not previous.edited and not note.edited and previous.pitch == note.pitch
                    and previous.end == note.start and previous.source_end is not None
                    and note.source_start is not None
                    and abs(note.source_start - previous.source_end) <= 2 * FFT_HOP / MODEL_RATE
                    and continuous_at(audio, note.source_start)):
                duration = note.end - previous.start
                confidence = previous.confidence
                if confidence is not None and note.confidence is not None:
                    confidence = (confidence * previous.length + note.confidence * note.length) / duration
                joined[-1] = replace(previous, length=duration, source_end=max(previous.source_end, note.source_end),
                                     confidence=confidence)
                continue
        joined.append(note)
    return joined


def analyze(path: Path, weights: dict[str, str], report, *, rhythm_audio: Path | None = None) -> Score:
    for model in selected_models(ANALYSIS_MODELS):
        if not valid(Path(weights.get(model.id, "")), model):
            raise AudioError(f"{model.name} 缺失或校验失败 · {model.purpose} · {model.source}")
    report(4, "正在解码音轨")
    audio = resample_mono(path)
    mix = resample_mono(rhythm_audio) if rhythm_audio else audio
    report(12, "正在加载 Basic Pitch")
    candidates = pitch_candidates(audio, weights["pitch"], report)
    if rhythm_audio:
        candidates = clean_stem_candidates(candidates, audio, mix)
    if not candidates:
        raise AudioError("未提取到可量化的音符，可试听原音或手动建谱")

    report(62, "正在加载 Beat This! 并识别拍点")
    import torch
    from beat_this.inference import Audio2Beats

    torch.set_num_threads(min(4, torch.get_num_threads()))
    tracker = Audio2Beats(checkpoint_path=weights["beat"], device="cpu")
    beats, downbeats = tracker(mix, MODEL_RATE)
    report(92, "筛选主旋律并进行节奏量化")
    score = make_grid(beats.tolist(), downbeats.tolist())
    score.engine = "Basic Pitch ICASSP 2022 + Beat This! final0"
    score.notes = join_sustained_notes(quantize(score, select_melody(candidates)), audio)
    score.key_pc = infer_key(score.notes)
    score.validate()
    return score
