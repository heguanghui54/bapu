"""Decode audio imports and play the unified score."""

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf

from bapu.guitar import TUNING, chord_pulses, guitar_arpeggio, guitar_voicing
from bapu.harmony import Harmony
from bapu.score import GRID, Note, Score, TPQ
from bapu.strum import add_recorded_strum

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
DECAYING_PROGRAMS = (0, 24, 25, 27, 33)
DUET_MELODY_GAIN = 1.24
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


def support_sustain(samples, held, rate):
    """Support the existing sample as it decays, with no additional attack."""
    block = max(1, round(rate * 0.04))
    frames = np.arange(0, len(samples), block)
    energy = np.add.reduceat(np.sum(samples * samples, axis=1), frames)
    length = np.diff(np.r_[frames, len(samples)])
    rms = np.sqrt(energy / (2 * length))
    reference = np.max(rms[:4])
    seconds = (frames + length / 2) / rate
    build = np.clip((seconds - 0.14) / 0.19, 0, 1)
    target = reference * 0.68 / (1 + 0.17 * seconds)
    correction = np.clip(target / np.maximum(rms, max(1e-5, reference * 0.012)), 1, 6)
    gains = 1 + build * (correction - 1)
    # The release follows the gain at note-off, so the sample can decay naturally.
    release_gain = np.interp(held, frames + length / 2, gains)
    steady = frames + length / 2 < held
    points = np.r_[0, (frames + length / 2)[steady], held]
    envelope = np.interp(np.arange(len(samples)), points, np.r_[1, gains[steady], release_gain])
    samples *= envelope[:, None]


def add_sample(audio, first, rate, pitch, onset, offset, program, velocity, fade, *, tail, gain=1.0, sustain=False):
    from bapu._soundfont import render_note

    held = max(1, offset - onset)
    left, right = max(first, onset), min(first + len(audio), onset + held + tail)
    if left >= right:
        return
    note_audio = np.empty((held + tail, 2), dtype=np.float32)
    render_note(sound_bank(), rate, program, pitch, velocity / 127, held, note_audio)
    if sustain and program in DECAYING_PROGRAMS and held >= round(0.24 * rate):
        support_sustain(note_audio, held, rate)
    note_audio[-len(fade):] *= fade
    excerpt = note_audio[left - onset:right - onset]
    if gain != 1:
        excerpt *= gain
    audio[left - first:right - first] += excerpt


def note_velocity(score: Score, note: Note) -> int:
    beat, subdivision = divmod(note.start % score.bar_ticks, score.beat_ticks)
    velocity = 86 if beat == 0 and subdivision == 0 else 78 if subdivision == 0 else 70
    return velocity + (5 if note.length >= score.beat_ticks else 0)


def add_melody(audio, first, rate, score, program, fade, time_at, *, gain=1.0):
    first_note = bisect_left(score.notes, first / rate - RELEASE_SECONDS - 0.16,
                             key=lambda note: time_at(note.end))
    for index in range(first_note, len(score.notes)):
        note = score.notes[index]
        onset, offset = time_at(note.start), time_at(note.end)
        if round(onset * rate) >= first + len(audio):
            break
        tail = RELEASE_SECONDS
        if index + 1 < len(score.notes):
            following = score.notes[index + 1]
            next_onset = time_at(following.start)
            # Reconnect rounding gaps only when the recording supports a connected phrase.
            if (0 < next_onset - offset <= 0.16 and following.start - note.end <= GRID
                    and not note.edited and not following.edited and note.source_end is not None
                    and following.source_start is not None and following.source_start - note.source_end <= 0.065):
                offset = next_onset
            if following.pitch == note.pitch:
                tail = min(tail, max(0, next_onset - offset) + 0.055)
        add_sample(audio, first, rate, note.pitch, round(onset * rate), round(offset * rate), program,
                   note_velocity(score, note), fade, tail=round(rate * tail), gain=gain, sustain=True)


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
    add_melody(audio, first, rate, score, program, fade, lambda tick: tick * 60 / (score.bpm * TPQ))
    np.clip(audio, -0.98, 0.98, out=audio)
    return audio, rate


@dataclass(frozen=True)
class GuitarStroke:
    onset: float
    offset: float
    velocity: int
    strings: tuple[tuple[int, int], ...]
    upstroke: bool | None = None


def guitar_strokes(score: Score, harmony: Harmony, duration: float):
    """Play accented downstrokes and lighter offbeat upstrokes within each chord."""
    for tick, next_tick, chord, changed in chord_pulses(score, harmony, duration, score.beat_ticks):
        frets = guitar_voicing(chord)
        if not frets:
            continue
        onset = score.audio_time(tick)
        interval = score.audio_time(next_tick) - onset
        if onset < 0 or onset >= duration or interval <= 0:
            continue
        strings = tuple((string, TUNING[string] + fret) for string, fret in enumerate(frets) if fret >= 0)
        beat, subdivision = divmod(tick % score.bar_ticks, score.beat_ticks)
        offbeat = score.audio_time(tick + score.beat_ticks // 2)
        end = min(duration, onset + interval)
        upstroke = subdivision == 0 and beat % 2 == 1 and end - offbeat >= 0.075
        velocity = 94 if changed or (beat == 0 and subdivision == 0) else 86 if subdivision == 0 else 78
        if upstroke:
            yield GuitarStroke(onset, offbeat, velocity, strings, False)
            yield GuitarStroke(offbeat, offbeat + (end - offbeat) * .80, 67, tuple(reversed(strings[-4:])), True)
        else:
            yield GuitarStroke(onset, onset + (end - onset) * .94, velocity, strings, False)


def guitar_events(score: Score, harmony: Harmony, duration: float, tablature: bool):
    if tablature:
        strokes = [GuitarStroke(score.audio_time(pluck.tick), min(duration, score.audio_time(pluck.end)),
                                pluck.velocity, ((pluck.string, pluck.pitch),))
                   for pluck in guitar_arpeggio(score, harmony, duration)]
    else:
        strokes = list(guitar_strokes(score, harmony, duration))
    if not strokes:
        raise AudioError("这个工程没有可播放的吉他和弦")
    return strokes


def add_guitar(audio, first, rate, strokes, fade, gain):
    for stroke in strokes:
        if stroke.upstroke is not None:
            add_recorded_strum(audio, first, rate, stroke.onset, stroke.offset, stroke.velocity,
                               stroke.strings, stroke.upstroke, gain)
        else:
            _, pitch = stroke.strings[0]
            add_sample(audio, first, rate, pitch, round(stroke.onset * rate), round(stroke.offset * rate),
                       GUITAR_PROGRAM, stroke.velocity, fade, tail=round(0.13 * rate), gain=gain)


def score_accompaniment(score: Score, harmony: Harmony | None, duration: float, *,
                        guitar: str | None, melody: bool, program: int):
    """Render only the requested output frames, on the recording's clock."""
    tablature = guitar == "tab"
    events = guitar_events(score, harmony, duration, tablature) if guitar and harmony else []
    longest = max((event.offset - event.onset for event in events), default=0) + 0.14

    @lru_cache(maxsize=4)
    def release_fade(rate):
        return np.linspace(1, 0, max(1, round(rate * 0.015)), dtype=np.float32)[:, None]

    def render(first, count, rate):
        audio = np.zeros((count, 2), dtype=np.float32)
        fade = release_fade(rate)
        left = bisect_left(events, first / rate - longest, key=lambda event: event.onset)
        right = bisect_left(events, (first + count + 1) / rate, lo=left, key=lambda event: event.onset)
        add_guitar(audio, first, rate, events[left:right], fade, 1.48 if tablature else 0.58)
        if melody:
            add_melody(audio, first, rate, score, program, fade, score.audio_time, gain=0.81 if events else 1.15)
        return audio

    return render


def render_arrangement(score: Score, harmony: Harmony, duration: float, *, start_s: float = 0,
                       program: int = 0, melody: bool = False, tablature: bool = False,
                       rate: int = 44100) -> tuple[np.ndarray, int]:
    """Play the guitar and optional lead against the same source beat positions."""
    strokes = guitar_events(score, harmony, duration, tablature)
    first = min(round(duration * rate), max(0, round(start_s * rate)))
    audio = np.zeros((round(duration * rate) - first, 2), dtype=np.float32)
    fade = np.linspace(1, 0, max(1, round(rate * 0.015)), dtype=np.float32)[:, None]
    guitar_gain = (0.66 if melody else 1.12) if tablature else (0.55 if melody else 0.88)
    add_guitar(audio, first, rate, strokes, fade, guitar_gain)
    if melody:
        add_melody(audio, first, rate, score, program, fade, score.audio_time, gain=DUET_MELODY_GAIN)
    if len(audio) >= len(fade):
        audio[-len(fade):] *= fade
    np.clip(audio, -0.98, 0.98, out=audio)
    return audio, rate
