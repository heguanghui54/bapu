"""Chord and key changes on the source recording's clock."""

from bisect import bisect_right
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

KEY = re.compile(r"([A-G])([#b]?)(m?)")
CHORD = re.compile(r"(?:N|[A-G][A-Za-z0-9#b()+°ø/.-]{0,23})")
NATURALS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass(frozen=True)
class Change:
    time_s: float
    value: str


@dataclass(frozen=True)
class Harmony:
    chords: list[Change]
    keys: list[Change]

    def validate(self, duration: float):
        if not self.keys or not any(mark.value != "N" for mark in self.chords):
            raise ValueError("和弦时间轴需要调性和至少一个可用和弦")
        for pattern, events in ((KEY, self.keys), (CHORD, self.chords)):
            previous = -1
            for event in events:
                if (type(event.time_s) not in (int, float) or not isfinite(event.time_s)
                        or not 0 <= event.time_s <= duration + 0.05 or event.time_s <= previous
                        or not isinstance(event.value, str) or not pattern.fullmatch(event.value)):
                    raise ValueError("和弦或调性的时间、顺序或名称无效")
                previous = event.time_s

    def key_at(self, position: float) -> str:
        return self.keys[max(0, bisect_right(self.keys, position, key=lambda item: item.time_s) - 1)].value

    def tonic_at(self, position: float) -> int:
        root, accidental, _mode = KEY.fullmatch(self.key_at(position)).groups()
        return (NATURALS[root] + (accidental == "#") - (accidental == "b")) % 12


def guitar_chord(symbol: str, flats: bool) -> str:
    equivalents = {"B#": "C", "C##": "D", "E#": "F", "F##": "G", "G##": "A", "B##": "C#"}
    if flats:
        equivalents.update({"A#": "Bb", "D#": "Eb", "G#": "Ab"})
    return re.sub(r"(^|/)([A-G](?:#{1,2}|b)?)",
                  lambda note: note[1] + equivalents.get(note[2], note[2]), symbol)


def key_name(value: str) -> str:
    letter, accidental, minor = KEY.fullmatch(value).groups()
    return letter + {"b": "♭", "#": "♯", "": ""}[accidental] + (" 小调" if minor else " 大调")


def from_dict(value: dict, duration: float) -> Harmony:
    harmony = Harmony([Change(**item) for item in value["chords"]], [Change(**item) for item in value["keys"]])
    harmony.validate(duration)
    return harmony


def read_tsv(path: Path, duration: float) -> Harmony:
    events: dict[str, dict[float, str]] = {"key": {}, "chord": {}}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t")
        if rows.fieldnames != ["kind", "time_s", "value"]:
            raise ValueError("请选择 SheetSage2 导出的和弦时间轴 TSV")
        for row in rows:
            kind, time, value = row["kind"], row["time_s"], row["value"]
            if kind not in events or time is None or value is None or None in row:
                raise ValueError("和弦时间轴记录不完整")
            seconds = float(time)
            if not isfinite(seconds) or seconds < 0:
                raise ValueError("和弦时间轴需要有效的原音秒数")
            events[kind][seconds] = value.strip()

    harmony = Harmony([Change(time, value) for time, value in sorted(events["chord"].items())],
                      [Change(time, value) for time, value in sorted(events["key"].items())])
    harmony.validate(duration)
    return Harmony([Change(event.time_s, guitar_chord(event.value, "b" in harmony.key_at(event.time_s)))
                    for event in harmony.chords], harmony.keys)
