"""Timed lyric lines and optional word onsets on the original audio clock."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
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
LEGACY_CJK = re.compile(r"[\u3400-\u9fff]")


@dataclass(frozen=True)
class Line:
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class Word:
    start_s: float
    text: str


@dataclass(frozen=True)
class Lyrics:
    lines: list[Line]
    word_starts: list[float]
    words: list[Word] = field(default_factory=list)
    fixed_word_starts: list[float] = field(default_factory=list)
    offset_s: float = 0

    def validate(self, duration: float):
        if not isfinite(self.offset_s) or abs(self.offset_s) > 60:
            raise ValueError("歌词校准范围为 −60 到 60 秒")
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
        if self.words and ([word.start_s for word in self.words] != self.word_starts
                           or any(not isinstance(word.text, str) or not word.text.strip() for word in self.words)):
            raise ValueError("逐字歌词时间和文字不匹配")
        if (self.fixed_word_starts != sorted(set(self.fixed_word_starts))
                or not set(self.fixed_word_starts) <= {word.start_s for word in self.words}):
            raise ValueError("固定字位必须对应逐字歌词时间轴")

    def line_at(self, seconds: float) -> Line | None:
        seconds -= self.offset_s
        index = bisect_right(self.lines, seconds, key=lambda line: line.start_s) - 1
        if index >= 0 and seconds < self.lines[index].end_s:
            return self.lines[index]
        return None

    def text_at(self, seconds: float) -> str:
        line = self.line_at(seconds)
        return line.text if line else ""

    def lyric_at(self, seconds: float) -> tuple[str, str, str, float | None]:
        """Return the displayed line split around the currently sounding word."""
        line = self.line_at(seconds)
        if line is None:
            return "", "", "", None
        first = bisect_left(self.word_starts, line.start_s)
        current = bisect_right(self.word_starts, seconds - self.offset_s) - 1
        if not self.words or current < first or self.word_starts[current] >= line.end_s:
            return line.text, "", "", None
        cursor = 0
        for word in self.words[first:current + 1]:
            start = line.text.find(word.text, cursor)
            if start < 0:
                return line.text, "", "", None
            cursor = start + len(word.text)
        return line.text[:start], word.text, line.text[cursor:], word.start_s

    def word_near(self, first: float, last: float) -> bool:
        left, right = sorted((first - self.offset_s, last - self.offset_s))
        index = bisect_left(self.word_starts, left - 0.035)
        return index < len(self.word_starts) and self.word_starts[index] <= right + 0.04

    def line_near(self, first: float, last: float) -> bool:
        left, right = sorted((first - self.offset_s, last - self.offset_s))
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
        text = clean_text(value[marker.end():last])
        if any(character.isalnum() for character in text):
            yield Word(seconds(marker[1]) + offset, text)


def read_lyrics(path: Path, duration: float) -> Lyrics:
    content = path.read_bytes()
    try:
        text = content.decode("utf-16" if content[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("gb18030")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    entries = {}
    words = {}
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
                for word in timed_words(raw, start - seconds(starts[0])):
                    words[word.start_s] = word
    elif suffix in (".srt", ".vtt"):
        for cue in CAPTION.finditer(text):
            first, last, raw = cue.groups()
            if clean_text(raw):
                entries[seconds(first)] = (seconds(last), clean_text(raw))
                for word in timed_words(raw, 0):
                    words[word.start_s] = word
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
    ordered = [words[time] for time in sorted(words) if 0 <= time < duration]
    lyrics = Lyrics(list(lines.values()), [word.start_s for word in ordered], ordered)
    lyrics.validate(duration)
    return lyrics


def lyrics_from_dict(data: dict, duration: float) -> Lyrics:
    lines = [Line(**line) for line in data["lines"]]
    starts = list(data["word_starts"])
    words = [Word(**word) for word in data.get("words", [])]
    if starts and "words" not in data:
        # Older projects saved bare timestamps. Recover text only for complete CJK rows.
        for line in lines:
            characters = LEGACY_CJK.findall(line.text)
            first, last = bisect_left(starts, line.start_s), bisect_left(starts, line.end_s)
            if (last - first != len(characters)
                    or len(characters) != sum(character.isalnum() for character in line.text)):
                break
            words.extend(Word(time, char) for time, char in zip(starts[first:last], characters))
        if [word.start_s for word in words] != starts:
            words.clear()
    lyrics = Lyrics(lines, starts, words, list(data.get("fixed_word_starts", [])), data.get("offset_s", 0))
    lyrics.validate(duration)
    return lyrics
