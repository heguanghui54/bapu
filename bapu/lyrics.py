"""Timed lyric lines and optional word onsets on the original audio clock."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

SUFFIXES = (".lrc", ".srt", ".vtt")
TIME = r"(?:\d+:)?\d+:\d{2}(?:[.,]\d{1,3})?"
LRC_TIME = re.compile(rf"\[({TIME})\]")
INLINE_TIME = re.compile(rf"<({TIME})>")
CAPTION = re.compile(rf"^({TIME})\s+-->\s+({TIME})[^\n]*\n([^\n].*?(?=\n[ \t]*\n|\Z))",
                     re.MULTILINE | re.DOTALL)
TAGS = re.compile(r"<[^>]*>")


@dataclass(frozen=True)
class Line:
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class Lyrics:
    lines: list[Line]
    word_starts: list[float]

    def validate(self, duration: float):
        if not self.lines:
            raise ValueError("歌词文件里没有落在这首歌里的时间轴")
        previous = -1
        for line in self.lines:
            if (not isfinite(line.start_s) or not isfinite(line.end_s)
                    or not 0 <= line.start_s < line.end_s <= duration or line.start_s <= previous
                    or not isinstance(line.text, str) or not line.text.strip()):
                raise ValueError("歌词行的时间、顺序或内容无效")
            previous = line.start_s
        previous = -1
        for time in self.word_starts:
            if not isfinite(time) or not previous < time < duration or time < 0:
                raise ValueError("逐字歌词时间轴无效")
            previous = time

    def text_at(self, seconds: float) -> str:
        index = bisect_right(self.lines, seconds, key=lambda line: line.start_s) - 1
        if index >= 0 and seconds < self.lines[index].end_s:
            return self.lines[index].text
        return ""

    def word_near(self, first: float, last: float) -> bool:
        left, right = sorted((first, last))
        index = bisect_left(self.word_starts, left - 0.035)
        return index < len(self.word_starts) and self.word_starts[index] <= right + 0.04

    def line_near(self, first: float, last: float) -> bool:
        left, right = sorted((first, last))
        index = bisect_left(self.lines, left - 0.04, key=lambda line: line.start_s)
        return index < len(self.lines) and self.lines[index].start_s <= right + 0.04


def seconds(value: str) -> float:
    return sum(float(part.replace(",", ".")) * 60 ** i
               for i, part in enumerate(reversed(value.split(":"))))


def clean_text(value: str) -> str:
    return " ".join(TAGS.sub("", value).split())


def timed_words(value: str, offset: float):
    markers = list(INLINE_TIME.finditer(value))
    for index, marker in enumerate(markers):
        last = markers[index + 1].start() if index + 1 < len(markers) else len(value)
        if any(character.isalnum() for character in clean_text(value[marker.end():last])):
            yield seconds(marker[1]) + offset


def read_lyrics(path: Path, duration: float) -> Lyrics:
    content = path.read_bytes()
    try:
        text = content.decode("utf-16" if content[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("gb18030")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    entries = {}
    words = set()
    suffix = path.suffix.lower()
    if suffix == ".lrc":
        shift = re.search(r"\[offset\s*:\s*([+-]?\d+)\]", text, re.IGNORECASE)
        offset = int(shift[1]) / 1000 if shift else 0
        for line in text.splitlines():
            starts = LRC_TIME.findall(line)
            raw = LRC_TIME.sub("", line).strip()
            if not starts or not clean_text(raw):
                continue
            for time in starts:
                start = seconds(time) + offset
                entries[start] = (None, clean_text(raw))
                words.update(timed_words(raw, start - seconds(starts[0])))
    elif suffix in (".srt", ".vtt"):
        for cue in CAPTION.finditer(text):
            first, last, raw = cue.groups()
            if clean_text(raw):
                entries[seconds(first)] = (seconds(last), clean_text(raw))
                words.update(timed_words(raw, 0))
    else:
        raise ValueError("请选择 LRC、SRT 或 VTT 歌词时间轴文件")
    starts = sorted(start for start in entries if start < duration)
    lines = {}
    for index, start in enumerate(starts):
        end, lyric = entries[start]
        if end is None:
            end = starts[index + 1] if index + 1 < len(starts) else duration
        if end > max(0, start):
            lines[max(0, start)] = Line(max(0, start), min(end, duration), lyric)
    lyrics = Lyrics(list(lines.values()), sorted(time for time in words if 0 <= time < duration))
    lyrics.validate(duration)
    return lyrics


def lyrics_from_dict(data: dict, duration: float) -> Lyrics:
    lyrics = Lyrics([Line(**line) for line in data["lines"]], list(data["word_starts"]))
    lyrics.validate(duration)
    return lyrics
