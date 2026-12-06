"""One score for editing, cueing the recording, and exporting."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from math import ceil, isfinite
from statistics import median

TPQ = 480
GRID = TPQ // 4
MAX_TICK = 10_000_000


@dataclass(frozen=True)
class Candidate:
    pitch: int
    start_s: float
    end_s: float
    confidence: float


@dataclass(frozen=True)
class Note:
    pitch: int
    start: int
    length: int
    source_start: float | None = None
    source_end: float | None = None
    confidence: float | None = None
    edited: bool = False

    @property
    def end(self) -> int:
        return self.start + self.length

    def validate(self) -> None:
        if any(type(value) is not int for value in (self.pitch, self.start, self.length)):
            raise ValueError("音符需要整数 MIDI 音高与拍位")
        if not 0 <= self.pitch <= 127 or self.start < 0 or self.length <= 0 or self.end > MAX_TICK:
            raise ValueError("音符音高、起点或时值超出范围")
        for timestamp in (self.source_start, self.source_end):
            if timestamp is not None and (not isfinite(timestamp) or timestamp < 0):
                raise ValueError("音符的原音时间无效")
        if (self.source_start is None) != (self.source_end is None):
            raise ValueError("音符的原音时间不完整")
        if self.source_start is not None and self.source_start >= self.source_end:
            raise ValueError("音符的原音结束时间必须晚于起点")
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise ValueError("音符的置信度超出范围")


@dataclass
class Score:
    bpm: float = 120
    numerator: int = 4
    denominator: int = 4
    offset_s: float = 0
    anchors: list[float] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    timing_label: str = "手动"
    engine: str = ""
    key_pc: int = 0
    verified: bool = False

    @property
    def beat_ticks(self) -> int:
        return TPQ * 4 // self.denominator

    @property
    def bar_ticks(self) -> int:
        return self.numerator * self.beat_ticks

    @property
    def seconds_per_beat(self) -> float:
        return 60 / self.bpm * 4 / self.denominator

    @property
    def playback_duration(self) -> float:
        return self.notes[-1].end * 60 / (self.bpm * TPQ) if self.notes else 0

    def audio_time(self, tick: int) -> float:
        """Map a score position to the recording, including detected rubato."""
        beat = tick / self.beat_ticks
        if len(self.anchors) > 1 and 0 <= beat <= len(self.anchors) - 1:
            index = min(int(beat), len(self.anchors) - 2)
            return self.anchors[index] + (beat - index) * (self.anchors[index + 1] - self.anchors[index])
        if self.anchors and beat >= 0:
            return self.anchors[-1] + (beat - len(self.anchors) + 1) * self.seconds_per_beat
        return self.offset_s + beat * self.seconds_per_beat

    def tick_at(self, seconds: float) -> float:
        if self.anchors and seconds >= self.anchors[0]:
            index = bisect_right(self.anchors, seconds) - 1
            if index < len(self.anchors) - 1:
                fraction = (seconds - self.anchors[index]) / (self.anchors[index + 1] - self.anchors[index])
                return self.beat_ticks * (index + fraction)
            return self.beat_ticks * (index + (seconds - self.anchors[index]) / self.seconds_per_beat)
        return (seconds - self.offset_s) / self.seconds_per_beat * self.beat_ticks

    def bar_count(self, audio_duration: float = 0) -> int:
        end = max(self.tick_at(audio_duration), max((note.end for note in self.notes), default=0))
        return max(1, ceil(end / self.bar_ticks))

    def notes_in_bar(self, bar: int) -> list[Note]:
        start = bar * self.bar_ticks
        return [note for note in self.notes if note.start < start + self.bar_ticks and note.end > start]

    def validate(self) -> None:
        if not isfinite(self.bpm) or not 20 <= self.bpm <= 400:
            raise ValueError("速度须在 20–400 BPM 之间")
        if type(self.numerator) is not int or not 2 <= self.numerator <= 12 or self.denominator not in (4, 8):
            raise ValueError("拍号须在 2–12 拍之间，以四分或八分音符为一拍")
        if not isfinite(self.offset_s) or not -60 <= self.offset_s <= 60:
            raise ValueError("第一小节起点须在 −60 至 60 秒之间")
        if self.anchors:
            if self.anchors[0] != self.offset_s or any(not isfinite(t) for t in self.anchors):
                raise ValueError("原音拍点无效")
            if any(not 0.035 <= end - start <= 3 for start, end in zip(self.anchors, self.anchors[1:])):
                raise ValueError("原音拍点间距无效")
        if not 0 <= self.key_pc <= 11 or type(self.key_pc) is not int:
            raise ValueError("简谱主音无效")
        previous_end = 0
        for note in self.notes:
            note.validate()
            if note.start < previous_end:
                raise ValueError("主旋律音符不能重叠")
            previous_end = note.end


def make_grid(beats: list[float], downbeats: list[float]) -> Score:
    beats = sorted(set(t for t in beats if isfinite(t) and t >= 0))
    intervals = [b - a for a, b in zip(beats, beats[1:]) if 0.24 <= b - a <= 1.5]
    if not intervals:
        return Score(timing_label="拍点不足 · 120 BPM / 4⁄4，可手动调整")

    period = median(intervals)
    on_grid = [beats[0]]
    for beat in beats[1:]:
        delta = beat - on_grid[-1]
        if delta >= period * 0.5:
            steps = max(1, round(delta / period))
            on_grid.extend(beat - delta * step / steps for step in range(steps - 1, -1, -1))

    bar_indices = sorted({
        index for downbeat in downbeats
        if isfinite(downbeat)
        for index in [min(range(len(on_grid)), key=lambda i: abs(on_grid[i] - downbeat))]
        if abs(on_grid[index] - downbeat) <= period * 0.35
    })
    lengths = [b - a for a, b in zip(bar_indices, bar_indices[1:])]
    votes = {count: lengths.count(count) for count in (2, 3, 4, 5, 6, 7)}
    numerator = max(votes, key=votes.get) if max(votes.values()) else 4
    phases = [index % numerator for index in bar_indices]
    phase = max(phases, key=phases.count) if phases else 0

    # Follow the detected downbeat phase backwards to cover pickups and intros.
    anchors = on_grid[phase:]
    if not anchors:
        anchors = on_grid[:]
    while anchors[0] > 0.04:
        anchors[0:0] = [anchors[0] - period * i for i in range(numerator, 0, -1)]
    label = "Beat This! 拍点与小节首拍" if bar_indices else "Beat This! 拍点 · 暂用 4⁄4"
    if len(bar_indices) == 1:
        label += " · 暂用 4⁄4"
    return Score(round(60 / period, 2), numerator, 4, anchors[0], anchors, timing_label=label)


def select_melody(candidates: list[Candidate]) -> list[Candidate]:
    """Prefer sustained, confident, connected lines among overlapping candidates."""
    ordered = sorted(candidates, key=lambda item: (item.end_s, item.start_s, item.pitch))
    ends = [item.end_s for item in ordered]
    totals = [0.0]
    links = [-1]
    for index, note in enumerate(ordered):
        previous = bisect_right(ends, note.start_s + 0.025, 0, index)
        duration = note.end_s - note.start_s
        register = max(0.68, 1 - max(0, 55 - note.pitch, note.pitch - 91) * 0.014)
        weight = duration ** 0.8 * note.confidence ** 1.5 * register
        proposed = totals[previous] + weight
        if proposed > totals[-1]:
            totals.append(proposed)
            links.append(index)
        else:
            totals.append(totals[-1])
            links.append(links[-1])
    chosen = []
    cursor = links[-1]
    while cursor >= 0:
        note = ordered[cursor]
        chosen.append(note)
        cursor = links[bisect_right(ends, note.start_s + 0.025, 0, cursor)]
    return list(reversed(chosen))


def quantize(score: Score, melody: list[Candidate]) -> list[Note]:
    notes = []
    for item in melody:
        start = max(0, round(score.tick_at(item.start_s) / GRID) * GRID)
        end = max(start + GRID, round(score.tick_at(item.end_s) / GRID) * GRID)
        if notes and notes[-1].end > start:
            previous = notes.pop()
            if previous.start < start:
                notes.append(Note(
                    previous.pitch, previous.start, start - previous.start,
                    previous.source_start, previous.source_end, previous.confidence,
                ))
            elif previous.confidence * previous.length > item.confidence * (end - start):
                notes.append(previous)
                continue
        notes.append(Note(item.pitch, start, end - start, item.start_s, item.end_s, item.confidence))
    return notes


def infer_key(notes: list[Note]) -> int:
    if not notes:
        return 0
    weights = [0] * 12
    for note in notes:
        weights[note.pitch % 12] += note.length
    major = (5, -3, 2, -3, 3, 2, -3, 4, -3, 2, -3, 1)
    return max(range(12), key=lambda key: sum(weights[(key + step) % 12] * weight for step, weight in enumerate(major)))


def write_midi(score: Score, file, *, program: int = 0) -> None:
    import mido

    score.validate()
    midi = mido.MidiFile(type=0, ticks_per_beat=TPQ)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("time_signature", numerator=score.numerator, denominator=score.denominator))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(score.bpm)))
    track.append(mido.Message("program_change", program=program))
    last = 0
    for note in score.notes:
        track.append(mido.Message("note_on", note=note.pitch, velocity=80, time=note.start - last))
        track.append(mido.Message("note_off", note=note.pitch, time=note.length))
        last = note.end
    midi.save(file=file)
