"""MP3 decoding and playback from the unified score."""

from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf

from bapu.score import Score, TPQ

INSTRUMENTS = {
    0: "三角钢琴",
    24: "尼龙弦吉他",
    25: "钢弦吉他",
    27: "清音电吉他",
    33: "电贝斯",
    40: "小提琴",
    42: "大提琴",
    73: "长笛",
}
RELEASE_SECONDS = 0.36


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


@lru_cache(maxsize=1)
def sound_bank():
    from bapu._soundfont import open_bank

    return open_bank(files("bapu").joinpath("sounds", "GeneralUser-GS.sf2").read_bytes())


def render_melody(score: Score, bar: int | None = None, rate: int = 44100, *,
                  start_s: float = 0, program: int = 0) -> tuple[np.ndarray, int]:
    from bapu._soundfont import render_note

    if program not in INSTRUMENTS:
        raise AudioError("无法识别这个试听音色")

    tick_samples = rate * 60 / (score.bpm * TPQ)
    tail = round(rate * RELEASE_SECONDS)
    if bar is None:
        last = round(score.notes[-1].end * tick_samples) + tail if score.notes else 0
        first = min(last, max(0, round(start_s * rate)))
    else:
        first = round(bar * score.bar_ticks * tick_samples)
        last = round((bar + 1) * score.bar_ticks * tick_samples)

    audio = np.zeros((last - first, 2), dtype=np.float32)
    fade_frames = max(1, min(tail, round(rate * 0.015)))
    fade = np.linspace(1, 0, fade_frames, dtype=np.float32)[:, None]
    for note in score.notes:
        onset = round(note.start * tick_samples)
        held = max(1, round(note.end * tick_samples) - onset)
        left, right = max(first, onset), min(last, onset + held + tail)
        if left >= right:
            continue
        note_audio = np.empty((held + tail, 2), dtype=np.float32)
        beat, subdivision = divmod(note.start % score.bar_ticks, score.beat_ticks)
        velocity = 86 if beat == 0 and subdivision == 0 else 78 if subdivision == 0 else 70
        velocity += 5 if note.length >= score.beat_ticks else 0
        render_note(sound_bank(), rate, program, note.pitch, velocity / 127, held, note_audio)
        note_audio[-fade_frames:] *= fade
        audio[left - first:right - first] += note_audio[left - onset:right - onset]
    np.clip(audio, -0.98, 0.98, out=audio)
    return audio, rate
