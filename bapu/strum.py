"""Play recorded steel strings and muted pick sweeps for a guitar stroke."""

from functools import lru_cache
from importlib.resources import files

import numpy as np
import soxr

from bapu.guitar import TUNING

SAMPLE_RATE = 32000
SAMPLED_FRETS = (0, 4, 8, 12)


@lru_cache(maxsize=1)
def recordings():
    with files("bapu").joinpath("sounds", "acoustic-strum.npz").open("rb") as stream, np.load(stream) as bank:
        return {name: bank[name].astype(np.float32) / 32768 for name in bank.files}


@lru_cache(maxsize=192)
def steel_string(string: int, pitch: int, rate: int) -> np.ndarray:
    open_pitch = TUNING[string]
    reference = open_pitch + min(SAMPLED_FRETS, key=lambda fret: abs(open_pitch + fret - pitch))
    sample = recordings()[f"string_{string}_{reference}"]
    return soxr.resample(sample, SAMPLE_RATE * 2 ** ((pitch - reference) / 12), rate)


@lru_cache(maxsize=8)
def pick_brush(upstroke: bool, rate: int) -> np.ndarray:
    name = "brush_up" if upstroke else "brush_down"
    return soxr.resample(recordings()[name], SAMPLE_RATE, rate)


def mix_recording(audio, first, sound, onset, cutoff, release, gain):
    start = max(first, onset)
    end = min(first + len(audio), onset + len(sound), cutoff + release)
    if start >= end:
        return
    samples = sound[start - onset:end - onset] * gain
    if end > cutoff:
        tail_start = max(start, cutoff)
        samples[tail_start - start:] *= 1 - np.arange(tail_start - cutoff, end - cutoff) / release
    audio[start - first:end - first] += samples[:, None]


def add_recorded_strum(audio, first, rate, onset, offset, velocity, strings, upstroke, gain):
    """Keep the voicing's pitches and use a real pick stroke over the string attacks."""
    start = round(onset * rate)
    cutoff = round(offset * rate)
    release = max(1, round(0.09 * rate))
    if cutoff + release <= first or start >= first + len(audio):
        return
    strength = gain * velocity / 88
    span = min(0.033 if upstroke else 0.052, (offset - onset) * 0.35)
    last = max(1, len(strings) - 1)
    for index, (string, pitch) in enumerate(strings):
        frame = round((onset + span * index / last) * rate)
        recording = steel_string(string, pitch, rate)
        mix_recording(audio, first, recording, frame, cutoff, release, strength * (0.60 - 0.17 * index / last))
    recording = pick_brush(upstroke, rate)
    mix_recording(audio, first, recording, start, cutoff, release, strength * (0.31 if upstroke else 0.25))
