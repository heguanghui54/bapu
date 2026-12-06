"""MP3 decoding and playback from the unified score."""

from pathlib import Path

import numpy as np
import soundfile as sf

from bapu.score import Score, TPQ


class AudioError(ValueError):
    pass


def open_audio(path: Path) -> sf.SoundFile:
    extension = path.suffix.lower()
    formats = {".mp3": ("MPEG", "MP3"), ".flac": ("FLAC",)}
    if extension not in formats:
        raise AudioError("请选择 MP3 或项目里的 FLAC 音轨")
    label = extension[1:].upper()
    if path.stat().st_size == 0:
        raise AudioError(f"{label} 文件为空（0 字节）")
    try:
        stream = sf.SoundFile(path)
    except sf.LibsndfileError as exc:
        raise AudioError(f"{label} 无法解码，文件可能损坏或缺少音频帧（{exc.error_string}）") from exc
    if stream.format not in formats[extension] or stream.frames < 1:
        stream.close()
        raise AudioError(f"文件没有可读的 {label} 音频帧")
    return stream


def probe(path: Path) -> float:
    if path.suffix.lower() != ".mp3":
        raise AudioError("请选择扩展名为 .mp3 的音频")
    with open_audio(path) as stream:
        for samples in stream.blocks(blocksize=65536, dtype="float32"):
            if samples.size and np.max(np.abs(samples)) >= 1e-4:
                return stream.frames / stream.samplerate
    raise AudioError("MP3 没有可分析的声音，录音为空白或几乎静音")


def decode(path: Path) -> tuple[np.ndarray, int]:
    with open_audio(path) as stream:
        rate = stream.samplerate
        samples = stream.read(dtype="float32", always_2d=True)
    if samples.size == 0 or np.max(np.abs(samples)) < 1e-4:
        raise AudioError("音轨没有可分析的声音，录音为空白或几乎静音")
    if not np.isfinite(samples).all():
        raise AudioError("音轨含有无效采样")
    return samples, rate


def read_segment(path: Path, start_s: float, end_s: float | None) -> tuple[np.ndarray, int]:
    with open_audio(path) as stream:
        rate = stream.samplerate
        if start_s >= stream.frames / rate or (end_s is not None and end_s <= 0):
            raise AudioError("这个小节位于原音范围之外")
        start = max(0, round(start_s * rate))
        end = min(stream.frames, round(end_s * rate)) if end_s is not None else stream.frames
        stream.seek(start)
        return stream.read(max(0, end - start), dtype="float32", always_2d=True), rate


def render_melody(score: Score, bar: int | None = None, rate: int = 44100, *,
                  start_s: float = 0) -> tuple[np.ndarray, int]:
    tick_samples = rate * 60 / (score.bpm * TPQ)
    if bar is None:
        end = score.notes[-1].end if score.notes else 0
        start = min(end, max(0, round(start_s * rate / tick_samples)))
        notes = score.notes
    else:
        start = bar * score.bar_ticks
        end = start + score.bar_ticks
        notes = score.notes_in_bar(bar)
    audio = np.zeros(round((end - start) * tick_samples), dtype=np.float32)
    for note in notes:
        if note.end <= start:
            continue
        first = round((max(start, note.start) - start) * tick_samples)
        last = round((min(end, note.end) - start) * tick_samples)
        seconds = np.arange(last - first) / rate
        phase = 2 * np.pi * 440 * 2 ** ((note.pitch - 69) / 12) * seconds
        signal = (np.sin(phase) + 0.23 * np.sin(2 * phase)) * 0.24
        ramp = min(round(rate * 0.008), len(signal) // 2)
        if ramp:
            envelope = np.linspace(0, 1, ramp)
            signal[:ramp] *= envelope
            signal[-ramp:] *= envelope[::-1]
        audio[first:last] = signal
    return audio, rate
