"""Playable chord voicings for a six-string guitar in standard tuning."""

from functools import lru_cache
from itertools import product
from dataclasses import dataclass, replace
from math import ceil
import re

from bapu.harmony import NATURALS, Harmony
from bapu.score import GRID, Score

TUNING = (40, 45, 50, 55, 59, 64)
NOTE = r"[A-G](?:[#b]{1,2})?"
SYMBOL = re.compile(rf"({NOTE})([^/]*)(?:/({NOTE}))?")
INTERVALS = {
    "": (0, 4, 7), "m": (0, 3, 7), "5": (0, 7),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7),
    "aug": (0, 4, 8), "dim": (0, 3, 6), "dim7": (0, 3, 6, 9),
    "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
    "mMaj7": (0, 3, 7, 11), "m7b5": (0, 3, 6, 10),
    "7sus4": (0, 5, 7, 10), "7sus2": (0, 2, 7, 10),
    "7b5": (0, 4, 6, 10), "7#5": (0, 4, 8, 10),
    "7b9": (0, 4, 7, 10, 1), "7#9": (0, 4, 7, 10, 3),
    "add9": (0, 4, 7, 2), "madd9": (0, 3, 7, 2),
    "6/9": (0, 4, 7, 9, 2),
    "9": (0, 4, 7, 10, 2), "maj9": (0, 4, 7, 11, 2), "m9": (0, 3, 7, 10, 2),
    "11": (0, 4, 7, 10, 2, 5), "m11": (0, 3, 7, 10, 2, 5),
    "13": (0, 4, 7, 10, 2, 9), "maj13": (0, 4, 7, 11, 2, 9), "m13": (0, 3, 7, 10, 2, 9),
}
ALIASES = {
    "M": "", "maj": "", "min": "m", "-": "m", "+": "aug", "°": "dim", "°7": "dim7",
    "ø": "m7b5", "ø7": "m7b5", "m7-5": "m7b5", "sus": "sus4", "7sus": "7sus4",
    "M7": "maj7", "M9": "maj9", "min7": "m7", "mmaj7": "mMaj7", "69": "6/9",
}
STANDARD_SHAPES = {
    "C": (-1, 3, 2, 0, 1, 0),
    "D": (-1, -1, 0, 2, 3, 2),
    "Dm": (-1, -1, 0, 2, 3, 1),
    "Dm/F": (-1, -1, 3, 2, 3, 1),
    "D7": (-1, -1, 0, 2, 1, 2),
    "Dm7": (-1, -1, 0, 2, 1, 1),
    "E": (0, 2, 2, 1, 0, 0),
    "Em": (0, 2, 2, 0, 0, 0),
    "F": (1, 3, 3, 2, 1, 1),
    "F/A": (-1, 0, 3, 2, 1, 1),
    "G": (3, 2, 0, 0, 0, 3),
    "Gm": (3, 5, 5, 3, 3, 3),
    "Gm7": (3, 5, 3, 3, 3, 3),
    "Ab": (4, 6, 6, 5, 4, 4),
    "A": (-1, 0, 2, 2, 2, 0),
    "Am": (-1, 0, 2, 2, 1, 0),
    "Bb": (-1, 1, 3, 3, 3, 1),
    "Cm7": (-1, 3, 5, 3, 4, 3),
}


def pitch_class(note: str) -> int:
    return (NATURALS[note[0]] + note.count("#") - note.count("b")) % 12


def chord_intervals(symbol: str) -> tuple[int, tuple[int, ...], int] | None:
    name = symbol.replace("♭", "b").replace("♯", "#").replace("Δ", "maj").replace("6/9", "69")
    parsed = SYMBOL.fullmatch(name)
    if not parsed:
        return None
    root, quality, slash = parsed.groups()
    quality = quality.replace("(", "").replace(")", "")
    intervals = INTERVALS.get(ALIASES.get(quality, quality))
    if not intervals:
        return None
    tonic = pitch_class(root)
    bass = pitch_class(slash) if slash else tonic
    return tonic, intervals, bass


def chord_tones(symbol: str) -> tuple[set[int], set[int], int] | None:
    chord = chord_intervals(symbol)
    if chord is None:
        return None
    tonic, intervals, bass = chord
    allowed = {(tonic + interval) % 12 for interval in intervals} | {bass}
    # The unaltered fifth is optional in extended chords. Keep the thirds,
    # alterations, and upper extension that identify the chord.
    required = allowed - {(tonic + 7) % 12} if len(allowed) > 4 and 7 in intervals else allowed
    return allowed, required | {bass}, bass


def finger_groups(frets: tuple[int, ...]) -> list[tuple[int, int, int]]:
    """Return (fret, first string, last string), keeping lower notes clear of a barre."""
    groups = []
    for fret in sorted({value for value in frets if value > 0}):
        first = last = None
        for string, value in enumerate(frets):
            if 0 <= value < fret and first is not None:
                groups.append((fret, first, last))
                first = last = None
            if value == fret:
                first = string if first is None else first
                last = string
        if first is not None:
            groups.append((fret, first, last))
    return groups


@lru_cache(maxsize=512)
def guitar_voicing(symbol: str) -> tuple[int, ...] | None:
    """Find a low, compact voicing with the named bass as its lowest note."""
    if symbol in STANDARD_SHAPES:
        return STANDARD_SHAPES[symbol]
    tones = chord_tones(symbol)
    if tones is None:
        return None
    allowed, required, bass = tones
    best = None
    best_cost = None
    for first in range(1, 13):
        frets = (0, *range(first, first + 4)) if first <= 3 else range(first, first + 4)
        options = [
            [(-1, -1), *((fret, pitch + fret) for fret in frets if (pitch + fret) % 12 in allowed)]
            for pitch in TUNING
        ]
        for combination in product(*options):
            sounding = [(index, pitch) for index, (_, pitch) in enumerate(combination) if pitch >= 0]
            if not sounding or min(pitch for _, pitch in sounding) % 12 != bass:
                continue
            pitch_classes = {pitch % 12 for _, pitch in sounding}
            if not required <= pitch_classes:
                continue
            shape = tuple(fret for fret, _ in combination)
            fingers = len(finger_groups(shape))
            if fingers > 4:
                continue
            pressed = [fret for fret in shape if fret > 0]
            position = min(pressed, default=0)
            span = max(pressed, default=0) - position
            gaps = sounding[-1][0] - sounding[0][0] + 1 - len(sounding)
            cost = (len(allowed - pitch_classes),
                    position * 2 + span * 2 + gaps * 5 + fingers - len(sounding) * 2,
                    -len(sounding), position, shape)
            if best_cost is None or cost < best_cost:
                best, best_cost = shape, cost
    return best


def chord_pulses(score: Score, harmony: Harmony, duration: float, step: int):
    """Yield score ticks and current chords, including offbeat changes."""
    unit = min(GRID, step)
    changes = {max(0, round(score.tick_at(change.time_s) / unit) * unit): change.value
               for change in harmony.chords}
    end_tick = max(0, ceil(score.tick_at(duration)))
    ticks = sorted(set(range(0, end_tick, step)) | {tick for tick in changes if tick < end_tick})
    chord = "N"
    for tick, next_tick in zip(ticks, [*ticks[1:], end_tick]):
        changed = tick in changes
        if changed:
            chord = changes[tick]
        yield tick, next_tick, chord, changed


@dataclass(frozen=True)
class Pluck:
    tick: int
    end: int
    string: int
    fret: int
    velocity: int

    @property
    def pitch(self) -> int:
        return TUNING[self.string] + self.fret


@lru_cache(maxsize=512)
def arpeggio_pattern(chord: str, frets: tuple[int, ...]) -> tuple[int, ...]:
    pitches = {string: TUNING[string] + fret for string, fret in enumerate(frets) if fret >= 0}
    bass = min(pitches, key=pitches.get)
    tonic, intervals, _ = chord_intervals(chord)
    pitches_by_tone = {pitch % 12: string for string, pitch in pitches.items() if string != bass}
    color_intervals = [step for step in intervals if step not in (0, 7)]
    guide = [pitches_by_tone[(tonic + step) % 12] for step in color_intervals
             if (tonic + step) % 12 in pitches_by_tone and (tonic + step) % 12 != pitches[bass] % 12]
    upper = [string for string in pitches if string not in (bass, *guide)]
    ascending = (guide + upper) or [bass]
    return (bass, *ascending[:3], bass, *ascending[3:], *reversed(ascending[:3]))


def guitar_arpeggio(score: Score, harmony: Harmony, duration: float) -> list[Pluck]:
    """Choose the performed string and fret once for both TAB and playback."""
    pulses = list(chord_pulses(score, harmony, duration, score.beat_ticks // 2))
    next_change = pulses[-1][1] if pulses else 0
    change_ends = []
    for tick, _, _, changed in reversed(pulses):
        change_ends.append(next_change)
        if changed:
            next_change = tick
    result = []
    step = 0
    for (tick, _, chord, changed), chord_end in zip(pulses, reversed(change_ends)):
        frets = guitar_voicing(chord)
        if not frets:
            continue
        if changed:
            step = 0
        pattern = arpeggio_pattern(chord, frets)
        string = pattern[step % len(pattern)]
        step += 1
        end = min(chord_end, tick + 2 * score.beat_ticks)
        if not 0 <= score.audio_time(tick) < duration:
            continue
        velocity = 85 if changed else 78 if string == pattern[0] else 73 if step in (2, 3) else 68
        result.append(Pluck(tick, end, string, frets[string], velocity))
    next_pluck = {}
    for index in range(len(result) - 1, -1, -1):
        pluck = result[index]
        end = min(pluck.end, next_pluck.get(pluck.string, pluck.end))
        result[index] = replace(pluck, end=end)
        next_pluck[pluck.string] = pluck.tick
    return result


def tablature_bars(score: Score, harmony: Harmony, duration: float) -> dict[int, list[Pluck]]:
    bars = {}
    for note in guitar_arpeggio(score, harmony, duration):
        bars.setdefault(note.tick // score.bar_ticks, []).append(note)
    return bars
