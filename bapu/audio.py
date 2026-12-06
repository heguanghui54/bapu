"""Decode audio imports and play the unified score."""

from functools import lru_cache
from importlib.resources import files
from math import ceil
from pathlib import Path

import numpy as np
import soundfile as sf

from bapu.guitar import TUNING, guitar_voicing
from bapu.harmony import Harmony
from bapu.score import GRID, Note, Score, TPQ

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
GUITAR_PROGRAM = 25
NATIVE_AUDIO_FORMATS = {
    ".mp3": ("MPEG", "MP3"),
    ".flac": ("FLAC",),
    ".wav": ("WAV", "WAVEX", "RF64"),
    ".wave": ("WAV", "WAVEX", "RF64"),
}
CONTAINER_SUFFIXES = (".mp4", ".m4a", ".aac", ".aiff", ".aif", ".ogg", ".opus", ".wma", ".mov")
AUDIO_SUFFIXES = (*NATIVE_AUDIO_FORMATS, *CONTAINER_SUFFIXES)
AUDIO_FILTER = "音频或视频文件 (" + " ".join("*" + suffix for suffix in AUDIO_SUFFIXES) + ")"


class AudioError(ValueError):
    pass


def open_audio(path: Path) -> sf.SoundFile:
    extension = path.suffix.lower()
    if extension not in NATIVE_AUDIO_FORMATS:
        raise AudioError("项目音频必须是 MP3、FLAC 或 WAV")
    label = extension[1:].upper()
    if path.stat().st_size == 0:
        raise AudioError(f"{label} 文件为空（0 字节）")
    try:
        stream = sf.SoundFile(path)
    except sf.LibsndfileError as exc:
        raise AudioError(f"{label} 无法解码，文件可能损坏或缺少音频帧（{exc.error_string}）") from exc
    if stream.format not in NATIVE_AUDIO_FORMATS[extension] or stream.frames < 1:
        stream.close()
        raise AudioError(f"文件没有可读的 {label} 音频帧")
    return stream


def probe(path: Path) -> float:
    with open_audio(path) as stream:
        for samples in stream.blocks(blocksize=65536, dtype="float32"):
            if samples.size and np.max(np.abs(samples)) >= 1e-4:
                return stream.frames / stream.samplerate
    raise AudioError("音频没有可分析的声音，录音为空白或几乎静音")


def extract_pcm(source: Path, output: Path) -> None:
    import av

    try:
        with source.open("rb") as file, av.open(file, options={"protocol_whitelist": "file"}) as container:
            stream = next(iter(container.streams.audio), None)
            if stream is None:
                raise AudioError("文件里没有音轨")
            frames = iter(container.decode(stream))
            first = next(frames, None)
            if first is None:
                raise AudioError("文件里没有可播放的音频采样")
            rate = first.sample_rate
            channels = min(2, len(first.layout.channels))
            layout = "mono" if channels == 1 else "stereo"
            resampler = av.AudioResampler(format="s32p", layout=layout, rate=rate)
            with sf.SoundFile(output, "w", rate, channels, subtype="PCM_24") as wav:
                for frame in resampler.resample(first):
                    wav.write(frame.to_ndarray().T)
                for decoded in frames:
                    for frame in resampler.resample(decoded):
                        wav.write(frame.to_ndarray().T)
                for frame in resampler.resample(None):
                    wav.write(frame.to_ndarray().T)
    except av.FFmpegError as exc:
        raise AudioError(f"无法解码音轨（{exc}）") from exc


def prepare_import(source: Path, output: Path) -> dict:
    extension = source.suffix.lower()
    if extension not in AUDIO_SUFFIXES:
        raise AudioError("此文件格式不支持导入")
    if extension in NATIVE_AUDIO_FORMATS:
        with open_audio(source) as stream:
            if stream.channels <= 2:
                return {"duration": probe(source), "converted": False}
    extract_pcm(source, output)
    return {"duration": probe(output), "converted": True}


def write_analysis_wav(source: Path, output: Path) -> None:
    with open_audio(source) as audio:
        with sf.SoundFile(output, "w", audio.samplerate, audio.channels, subtype="PCM_24") as wav:
            for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
                wav.write(block)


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


def add_sample(audio, first, rate, pitch, onset, offset, program, velocity, fade, *, tail, gain=1.0):
    from bapu._soundfont import render_note

    held = max(1, offset - onset)
    left, right = max(first, onset), min(first + len(audio), onset + held + tail)
    if left >= right:
        return
    note_audio = np.empty((held + tail, 2), dtype=np.float32)
    render_note(sound_bank(), rate, program, pitch, velocity / 127, held, note_audio)
    note_audio[-len(fade):] *= fade
    excerpt = note_audio[left - onset:right - onset]
    if gain != 1:
        excerpt *= gain
    audio[left - first:right - first] += excerpt


def note_velocity(score: Score, note: Note) -> int:
    beat, subdivision = divmod(note.start % score.bar_ticks, score.beat_ticks)
    velocity = 86 if beat == 0 and subdivision == 0 else 78 if subdivision == 0 else 70
    return velocity + (5 if note.length >= score.beat_ticks else 0)


def render_melody(score: Score, bar: int | None = None, rate: int = 44100, *,
                  start_s: float = 0, program: int = 0) -> tuple[np.ndarray, int]:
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
        add_sample(audio, first, rate, note.pitch, round(note.start * tick_samples), round(note.end * tick_samples),
                   program, note_velocity(score, note), fade, tail=tail)
    np.clip(audio, -0.98, 0.98, out=audio)
    return audio, rate


def guitar_strokes(score: Score, harmony: Harmony, duration: float):
    """Yield one strum per beat, plus chord changes that fall between beats."""
    unit = min(GRID, score.beat_ticks)
    changes = {max(0, round(score.tick_at(change.time_s) / unit) * unit): change.value
               for change in harmony.chords}
    end_tick = max(0, ceil(score.tick_at(duration)))
    ticks = sorted(set(range(0, end_tick, score.beat_ticks)) | {tick for tick in changes if tick < end_tick})
    frets = None
    for tick, next_tick in zip(ticks, [*ticks[1:], end_tick]):
        if tick in changes:
            frets = guitar_voicing(changes[tick])
        if not frets:
            continue
        onset = score.audio_time(tick)
        interval = score.audio_time(next_tick) - onset
        if onset < 0 or onset >= duration or interval <= 0:
            continue
        held = min(interval, (score.audio_time(tick + score.beat_ticks) - onset) * 0.78)
        velocity = 81 if tick % score.bar_ticks == 0 else 68 if tick % score.beat_ticks == 0 else 64
        pitches = tuple(pitch + fret for pitch, fret in zip(TUNING, frets) if fret >= 0)
        yield onset, min(duration, onset + held), velocity, pitches


def render_arrangement(score: Score, harmony: Harmony, duration: float, *, start_s: float = 0,
                       program: int = 0, melody: bool = False, rate: int = 44100) -> tuple[np.ndarray, int]:
    """Play the guitar and optional lead against the same source beat positions."""
    strokes = list(guitar_strokes(score, harmony, duration))
    if not strokes:
        raise AudioError("这个工程没有可播放的吉他和弦")
    first = min(round(duration * rate), max(0, round(start_s * rate)))
    audio = np.zeros((round(duration * rate) - first, 2), dtype=np.float32)
    fade = np.linspace(1, 0, max(1, round(rate * 0.015)), dtype=np.float32)[:, None]
    for onset, offset, velocity, pitches in strokes:
        stagger = min(0.009, (offset - onset) / (2 * len(pitches)))
        for string, pitch in enumerate(pitches):
            add_sample(audio, first, rate, pitch, round((onset + string * stagger) * rate), round(offset * rate),
                       GUITAR_PROGRAM, velocity - min(9, string * 2), fade, tail=round(0.13 * rate),
                       gain=0.42 if melody else 0.65)
    if melody:
        for note in score.notes:
            add_sample(audio, first, rate, note.pitch, round(score.audio_time(note.start) * rate),
                       round(score.audio_time(note.end) * rate), program, note_velocity(score, note), fade,
                       tail=round(RELEASE_SECONDS * rate), gain=0.86)
    if len(audio) >= len(fade):
        audio[-len(fade):] *= fade
    np.clip(audio, -0.98, 0.98, out=audio)
    return audio, rate
