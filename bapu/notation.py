"""Numbered notation shared by the score editor and the PDF renderer."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen
from PySide6.QtWidgets import QAbstractScrollArea

from bapu.guitar import Pluck, finger_groups, guitar_voicing, tablature_bars
from bapu.harmony import Harmony, key_name
from bapu.lyrics import Lyrics
from bapu.score import GRID, Score, TPQ

KEY_NAMES = ("C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
TONES = ("1", "♭2", "2", "♭3", "3", "4", "♯4", "5", "♭6", "6", "♭7", "7")
LENGTHS = (TPQ * 4, TPQ * 3, TPQ * 2, TPQ * 3 // 2, TPQ, TPQ * 3 // 4, TPQ // 2, TPQ * 3 // 8, GRID)
INK = QColor("#1e293b")
MUTED = QColor("#526177")
ACCENT = QColor("#304d9b")
HARMONY_HEIGHT = 86
TAB_HEIGHT = 91
LYRIC_HEIGHT = 31


@dataclass(frozen=True)
class Symbol:
    tick: int
    duration: int
    pitch: int | None
    tie_in: bool = False
    tie_out: bool = False
    edited: bool = False


@dataclass(frozen=True)
class LyricMark:
    tick: float
    text: str
    on_note: bool
    continues_note: bool = False
    source_s: float | None = None


def lyric_bars(score: Score, lyrics: Lyrics | None, duration: float = float("inf")) -> dict[int, list[LyricMark]]:
    if not lyrics or not lyrics.words or not score.notes:
        return {}
    words = [word for word in lyrics.words if 0 <= word.start_s + lyrics.offset_s < duration]
    times = [word.start_s + lyrics.offset_s for word in words]
    fixed = set(lyrics.fixed_word_starts)
    source_notes = sorted((note.source_start if note.source_start is not None else score.audio_time(note.start),
                           note.start) for note in score.notes)
    raw_ticks = [max(0, score.tick_at(time)) for time in times]
    starts = [time for time, _ in source_notes]
    matches = []
    last_tick = -1
    for index, word in enumerate(words):
        time = times[index]
        if word.start_s in fixed:
            continue
        before = max(time - 0.22, (times[index - 1] + time) / 2) if index else time - 0.22
        after = min(time + 0.22, (time + times[index + 1]) / 2) if index + 1 < len(words) else time + 0.22
        candidates = source_notes[bisect_left(starts, before):bisect_left(starts, after)]
        match = min((entry for entry in candidates if entry[1] > last_tick),
                    key=lambda entry: abs(entry[0] - time), default=None)
        if match:
            last_tick = match[1]
            matches.append((index, last_tick))

    # Keep an unmatched word on the imported clock, adjusted between neighboring matched onsets.
    by_index = dict(matches)
    result = {}
    match_indexes = [index for index, _ in matches]
    note_ticks = [note.start for note in score.notes]
    for index, word in enumerate(words):
        continues_note = False
        if index in by_index:
            tick = by_index[index]
        elif word.start_s in fixed:
            # A checked syllable boundary is independent of note-ons and their quantization.
            tick = raw_ticks[index]
            insertion = bisect_left(match_indexes, index)
            if insertion:
                tick = max(matches[insertion - 1][1] + 0.01, tick)
            if insertion < len(matches):
                tick = min(matches[insertion][1] - 0.01, tick)
            note_index = bisect_right(note_ticks, tick) - 1
            continues_note = (note_index >= 0 and score.notes[note_index].start < tick < score.notes[note_index].end)
        else:
            insertion = bisect_left(match_indexes, index)
            if 0 < insertion < len(matches):
                left, first = matches[insertion - 1]
                right, last = matches[insertion]
                fraction = (word.start_s - words[left].start_s) / (words[right].start_s - words[left].start_s)
                estimate = first + (last - first) * fraction
                tick = max(first + 0.01, min(last - 0.01, estimate))
            else:
                tick = raw_ticks[index]
                if matches:
                    neighbor, linked = matches[0 if insertion == 0 else -1]
                    tick = max(0, tick + linked - raw_ticks[neighbor])
        result.setdefault(int(tick // score.bar_ticks), []).append(
            LyricMark(tick, word.text, index in by_index, continues_note, word.start_s))
    return result


def split_interval(start: int, end: int, bar_start: int, beat_ticks: int, note=None) -> list[Symbol]:
    pieces = []
    while start < end:
        in_beat = (start - bar_start) % beat_ticks
        limit = min(end - start, beat_ticks - in_beat) if in_beat else end - start
        length = next((value for value in LENGTHS if value <= limit), limit)
        pieces.append(Symbol(
            start, length, note.pitch if note else None,
            bool(note and start > note.start), bool(note and start + length < note.end),
            bool(note and note.edited),
        ))
        start += length
    return pieces


def symbols(score: Score, bar: int) -> list[Symbol]:
    start = bar * score.bar_ticks
    cursor, end = start, start + score.bar_ticks
    result = []
    for note in score.notes_in_bar(bar):
        first, last = max(note.start, start), min(note.end, end)
        result.extend(split_interval(cursor, first, start, score.beat_ticks))
        result.extend(split_interval(first, last, start, score.beat_ticks, note))
        cursor = last
    result.extend(split_interval(cursor, end, start, score.beat_ticks))
    return result


def notation_font(size: int, weight=QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPixelSize(size)
    font.setWeight(weight)
    return font


def measure_chords(harmony: Harmony, score: Score, bar: int) -> list[tuple[float, str]]:
    start = bar * score.bar_ticks
    end = start + score.bar_ticks
    carried = "N"
    labels = []
    for change in harmony.chords:
        tick = max(0, score.tick_at(change.time_s))
        if tick < start:
            carried = change.value
        elif tick >= end:
            break
        else:
            labels.append((tick, "N.C." if change.value == "N" else change.value))
    if carried != "N" and (not labels or labels[0][0] > start + GRID / 2):
        labels.insert(0, (start, carried))
    return labels


def draw_fretboard(painter: QPainter, frets: tuple[int, ...]) -> None:
    first = 1 if max(frets) <= 4 else min(fret for fret in frets if fret > 0)
    left, top = -18.0, 28.0
    string_spacing, fret_spacing = 7.2, 9.5
    right = left + 5 * string_spacing
    bottom = top + 4 * fret_spacing
    painter.setPen(QPen(MUTED, 0.85))
    for string in range(6):
        x = left + string * string_spacing
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
    for fret in range(5):
        painter.setPen(QPen(INK if fret == 0 and first == 1 else MUTED, 2 if fret == 0 and first == 1 else 0.8))
        y = top + fret * fret_spacing
        painter.drawLine(QPointF(left, y), QPointF(right, y))
    if first > 1:
        painter.setFont(notation_font(9))
        painter.setPen(MUTED)
        painter.drawText(QRectF(left - 17, top, 14, 10), Qt.AlignmentFlag.AlignRight, str(first))

    painter.setPen(QPen(INK, 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for string, fret in enumerate(frets):
        x = left + string * string_spacing
        if fret == 0:
            painter.drawEllipse(QPointF(x, top - 6), 2.1, 2.1)
        elif fret < 0:
            painter.drawLine(QPointF(x - 2, top - 8), QPointF(x + 2, top - 4))
            painter.drawLine(QPointF(x - 2, top - 4), QPointF(x + 2, top - 8))

    painter.setBrush(ACCENT)
    for fret, low, high in finger_groups(frets):
        x = left + low * string_spacing
        y = top + (fret - first + 0.5) * fret_spacing
        if low == high:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), 2.7, 2.7)
        else:
            painter.setPen(QPen(ACCENT, 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x, y), QPointF(left + high * string_spacing, y))


def draw_chords(painter: QPainter, labels, x_at) -> None:
    if not labels:
        return
    font = notation_font(15, QFont.Weight.DemiBold)
    metrics = QFontMetricsF(font)
    widths = [max(65.0, metrics.horizontalAdvance(chord) + 8) for _, chord in labels]
    remaining = sum(widths)
    scale = min(1.0, 382 / remaining)
    left = 9.0
    for (tick, chord), width in zip(labels, widths):
        onset = x_at(tick)
        cell = width * scale
        x = min(391 - remaining * scale, max(left, onset - cell / 2))
        center = x + cell / 2
        remaining -= width
        left = x + cell
        painter.save()
        painter.translate(center, 24)
        painter.scale(scale, scale)
        painter.setFont(font)
        painter.setPen(ACCENT)
        painter.drawText(QRectF(-width / 2, 0, width, 16), Qt.AlignmentFlag.AlignCenter, chord)
        if chord != "N.C.":
            frets = guitar_voicing(chord)
            if frets:
                draw_fretboard(painter, frets)
            else:
                painter.setFont(notation_font(10))
                painter.setPen(MUTED)
                painter.drawText(QRectF(-width / 2, 26, width, 16), Qt.AlignmentFlag.AlignCenter, "暂无指法")
        painter.restore()
        # Keep the onset exact even when adjacent diagrams need extra space.
        painter.setPen(QPen(QColor("#a7b9d8"), 0.8))
        painter.drawLine(QPointF(center, 92), QPointF(onset, 100))
        painter.drawLine(QPointF(onset, 100), QPointF(onset, 105))


def draw_tablature(painter: QPainter, plucks: list[Pluck], x_at, top: float,
                   beat_ticks: int, background: QColor) -> None:
    painter.setFont(notation_font(9))
    for line, name in enumerate(("e", "B", "G", "D", "A", "E")):
        y = top + line * 10
        painter.setPen(QPen(MUTED, 0.8))
        painter.drawLine(QPointF(24, y), QPointF(386, y))
        painter.drawText(QRectF(9, y - 5, 11, 10), Qt.AlignmentFlag.AlignCenter, name)
    painter.drawLine(QPointF(24, top), QPointF(24, top + 50))
    painter.drawLine(QPointF(386, top), QPointF(386, top + 50))

    painter.setFont(notation_font(14, QFont.Weight.DemiBold))
    baseline = top + 61
    beat_positions = []
    for pluck in plucks:
        x = min(381, max(29, x_at(pluck.tick)))
        y = top + (5 - pluck.string) * 10
        label = str(pluck.fret)
        width = 9 * len(label) + 3
        painter.setPen(INK)
        painter.fillRect(QRectF(x - width / 2, y - 5, width, 10), background)
        painter.drawText(QRectF(x - width / 2, y - 8, width, 16), Qt.AlignmentFlag.AlignCenter, label)
        painter.setPen(QPen(MUTED, 0.8))
        painter.drawLine(QPointF(x, baseline - 4), QPointF(x, baseline + 10))
        beat_positions.append((pluck.tick, x))
    for (tick, x), (next_tick, next_x) in zip(beat_positions, beat_positions[1:]):
        if tick // beat_ticks == next_tick // beat_ticks:
            painter.setPen(QPen(MUTED, 1.6))
            painter.drawLine(QPointF(x, baseline + 10), QPointF(next_x, baseline + 10))
            if next_tick - tick < beat_ticks // 2:
                painter.drawLine(QPointF(x, baseline + 7), QPointF(next_x, baseline + 7))


def draw_measure(painter: QPainter, rect: QRectF, score: Score, bar: int, selected=False, show_edits=False, *,
                 harmony: Harmony | None = None, tab: list[Pluck] | None = None,
                 lyrics: list[LyricMark] | None = None, play_tick: float | None = None,
                 active_word: float | None = None) -> None:
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.left(), rect.top())
    harmony_height = HARMONY_HEIGHT if harmony else 0
    tablature_height = TAB_HEIGHT if tab is not None else 0
    lyric_height = LYRIC_HEIGHT if lyrics is not None else 0
    height = 102 + harmony_height + tablature_height + lyric_height
    painter.scale(rect.width() / 400, rect.height() / height)
    painter.setPen(QPen(ACCENT if play_tick is not None else QColor("#d5dfe9"), 1))
    background = QColor("#eaf0ff") if selected or play_tick is not None else QColor("#ffffff")
    painter.setBrush(background)
    painter.drawRoundedRect(QRectF(1, 1, 398, height - 2), 8, 8)
    painter.setPen(ACCENT if selected else MUTED)
    painter.setFont(notation_font(12, QFont.Weight.DemiBold))
    painter.drawText(QRectF(12, 5, 58, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{bar + 1:02d}")
    if harmony:
        key = harmony.key_at(score.audio_time(bar * score.bar_ticks))
        painter.drawText(QRectF(65, 5, 320, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, key_name(key))

    beginning, width = 16, 368
    center = 54 + harmony_height + tablature_height
    events = symbols(score, bar)
    marks = {}
    for mark in lyrics or ():
        marks.setdefault(mark.tick, []).append(mark)
    bar_end = (bar + 1) * score.bar_ticks
    ticks = sorted({event.tick for event in events} | marks.keys())
    ticks.append(bar_end)
    units = [max(GRID, last - first) for first, last in zip(ticks, ticks[1:])]
    metrics = QFontMetricsF(notation_font(16))
    minima = [max(17, min(85, metrics.horizontalAdvance("".join(mark.text for mark in marks.get(tick, ()))) + 4))
              for tick in ticks[:-1]]
    reserve = min(1, width * 0.83 / sum(minima))
    flexible = width - reserve * sum(minima)
    unit_total = sum(units)
    columns = {}
    centers = []
    for tick, minimum, unit in zip(ticks, minima, units):
        cell_width = minimum * reserve + flexible * unit / unit_total
        left_center = beginning + min(cell_width, max(25, minimum)) / 2
        columns[tick] = cell_width, left_center
        centers.append(left_center)
        beginning += cell_width
    centers.append(beginning)

    def x_at(tick):
        index = min(len(ticks) - 2, bisect_right(ticks, tick) - 1)
        fraction = (tick - ticks[index]) / (ticks[index + 1] - ticks[index])
        return centers[index] + fraction * (centers[index + 1] - centers[index])

    if harmony:
        draw_chords(painter, measure_chords(harmony, score, bar), x_at)
    if tab is not None:
        draw_tablature(painter, tab, x_at, 24 + harmony_height, score.beat_ticks, background)

    for event in events:
        cell_width, left_center = columns[event.tick]
        right = x_at(event.tick + event.duration)
        color = ACCENT if show_edits and event.edited else INK
        painter.setBrush(color)
        painter.setPen(QPen(color, 1.3))
        size = max(9, min(19, cell_width - 3))
        painter.setFont(notation_font(int(size), QFont.Weight.DemiBold))
        if event.pitch is None:
            tone, octave = "0", 0
        else:
            tonic = harmony.tonic_at(score.audio_time(event.tick)) if harmony else score.key_pc
            octave, tone_index = divmod(event.pitch - (60 + tonic), 12)
            tone = TONES[tone_index]
        if tone[0] in "♭♯":
            painter.setFont(notation_font(max(7, int(size * 0.65))))
            painter.drawText(QRectF(left_center - size * 0.9, center - 13, size * 0.75, 17),
                             Qt.AlignmentFlag.AlignCenter, tone[0])
            painter.setFont(notation_font(int(size), QFont.Weight.DemiBold))
        painter.drawText(QRectF(left_center - size / 2, center - 15, size, 29), Qt.AlignmentFlag.AlignCenter, tone[-1])
        base = event.duration
        dotted = base in (TPQ * 3, TPQ * 3 // 2, TPQ * 3 // 4, TPQ * 3 // 8)
        if dotted:
            base = base * 2 // 3
        underlines = 0
        while base < TPQ and underlines < 3:
            base *= 2
            underlines += 1
            y = center + 13 + underlines * 3
            painter.drawLine(QRectF(left_center - size * 0.27, y, size * 0.54, 0).topLeft(),
                             QRectF(left_center - size * 0.27, y, size * 0.54, 0).topRight())
        dashes = max(0, base // TPQ - 1)
        for index in range(dashes):
            x = left_center + (index + 1) * (right - left_center) / (dashes + 1)
            painter.drawRect(QRectF(x - 4, center, min(12, (right - left_center) / (dashes + 1) * 0.6), 1))
        if dotted:
            x = right - 5 if dashes else left_center + size * 0.46
            painter.drawEllipse(QRectF(x, center + 1, 2, 2))
        for index in range(abs(octave)):
            y = center - 17 - index * 3 if octave > 0 else center + 16 + underlines * 3 + index * 3
            painter.drawEllipse(QRectF(left_center - 1, y, 2, 2))
        if event.tie_out or event.tie_in:
            path = QPainterPath()
            y = center - 19 - max(0, octave) * 3
            if event.tie_in and event.tick == ticks[0]:
                path.moveTo(12, y - 6)
                path.quadTo((12 + left_center) / 2, y - 8, left_center, y)
            if event.tie_out:
                path.moveTo(left_center, y)
                if event.tick + event.duration == bar_end:
                    path.quadTo((left_center + right) / 2, y - 9, right, y - 6)
                else:
                    path.quadTo((left_center + right) / 2, y - 12, right, y)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
    for tick, labels in marks.items():
        _, x = columns[tick]
        index = bisect_left(ticks, tick)
        left_gap = x - centers[index - 1] if index else x * 2
        available = max(10, min(left_gap, centers[index + 1] - x) - 1)
        text = "".join(label.text for label in labels)
        font_size = min(16, max(8, int(16 * available / max(1, metrics.horizontalAdvance(text)))))
        on_note = all(label.on_note for label in labels)
        continuation = all(label.continues_note for label in labels)
        active = active_word is not None and any(label.source_s == active_word for label in labels)
        if active:
            text_width = metrics.horizontalAdvance(text) * font_size / 16
            painter.fillRect(QRectF(x - text_width / 2 - 3, center + 39, text_width + 6, 22), QColor("#d8e5ff"))
        painter.setFont(notation_font(font_size, QFont.Weight.DemiBold if active else QFont.Weight.Normal))
        painter.setPen(INK if on_note or continuation else MUTED)
        if not on_note:
            if continuation:
                painter.setPen(QPen(ACCENT, 0.9))
            painter.drawLine(QPointF(x, center + (30 if continuation else 33)), QPointF(x, center + 37))
            painter.setPen(INK if continuation else MUTED)
        if active:
            painter.setPen(ACCENT)
        painter.drawText(QRectF(x - 100, center + 39, 200, 22), Qt.AlignmentFlag.AlignCenter, text)
    if play_tick is not None:
        painter.fillRect(QRectF(x_at(play_tick) - 4, height - 8, 8, 3), ACCENT)
    painter.restore()


def write_pdf(score: Score, title: str, bars: int, path: Path, *, harmony: Harmony | None = None,
              tabs: dict[int, list[Pluck]] | None = None, lyrics: Lyrics | None = None) -> None:
    score.validate()
    words_by_bar = lyric_bars(score, lyrics, score.audio_time(bars * score.bar_ticks))
    bars = max(bars, max(words_by_bar, default=-1) + 1)
    with NamedTemporaryFile(prefix=".bapu-", suffix=".pdf", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        writer = QPdfWriter(str(temporary))
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        writer.setResolution(144)
        writer.setTitle(title)
        writer.setCreator("Bapu")
        painter = QPainter(writer)
        if not painter.isActive():
            raise OSError("无法创建 PDF 文件")
        try:
            page = writer.pageLayout().paintRectPixels(144)
            scale = page.width() / 550
            page_height = page.height() / scale
            measure_height = 102 + (HARMONY_HEIGHT if harmony else 0) + (TAB_HEIGHT if tabs is not None else 0)
            if words_by_bar:
                measure_height += LYRIC_HEIGHT
            row_height = 69 if measure_height == 102 else round(measure_height * 271 / 400) + 5
            rows = int((page_height - 96) / row_height)
            per_page = 2 * rows
            for start in range(0, bars, per_page):
                if start and not writer.newPage():
                    raise OSError("无法写入 PDF 页")
                painter.save()
                painter.scale(scale, scale)
                painter.setPen(INK)
                painter.setFont(notation_font(23, QFont.Weight.DemiBold))
                painter.drawText(0, 25, QFontMetricsF(painter.font()).elidedText(title, Qt.TextElideMode.ElideRight, 550))
                painter.setFont(notation_font(12))
                status = "已校对" if score.verified else "待校对"
                tonic = harmony.tonic_at(score.audio_time(0)) if harmony else score.key_pc
                meta = f"1 = {KEY_NAMES[tonic]}   ·   {score.numerator}/{score.denominator}   ·   ♩ = {score.bpm:g}   ·   {status}"
                if harmony:
                    meta += "   ·   SheetSage2 和弦与调性"
                if tabs is not None:
                    meta += "   ·   TAB EADGBE"
                painter.drawText(0, 46, meta)
                for index in range(min(per_page, bars - start)):
                    bar = start + index
                    draw_measure(painter, QRectF((index % 2) * 279, 62 + (index // 2) * row_height, 271, row_height - 5),
                                 score, bar, harmony=harmony, tab=tabs.get(bar, []) if tabs is not None else None,
                                 lyrics=words_by_bar.get(bar, []) if words_by_bar else None)
                painter.setPen(MUTED)
                painter.drawText(QRectF(0, page_height - 22, 550, 16), Qt.AlignmentFlag.AlignRight,
                                 f"{start // per_page + 1} / {(bars + per_page - 1) // per_page}")
                painter.restore()
        finally:
            painter.end()
        del writer
        if temporary.stat().st_size == 0:
            raise OSError("PDF 文件为空")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ScoreBoard(QAbstractScrollArea):
    def __init__(self, on_select):
        super().__init__()
        self.score = None
        self.harmony = None
        self.tabs = None
        self.words_by_bar = {}
        self.play_tick = None
        self.active_word = None
        self.bars = 0
        self.selected = 0
        self.on_select = on_select
        self.setMinimumHeight(230)
        self.verticalScrollBar().valueChanged.connect(lambda _: self.viewport().update())

    def sizeHint(self):
        return QSize(620, 370)

    def columns(self):
        return max(1, min(3, self.viewport().width() // 270))

    def row_height(self):
        return (112 + (HARMONY_HEIGHT if self.harmony else 0) + (TAB_HEIGHT if self.tabs is not None else 0)
                + (LYRIC_HEIGHT if self.words_by_bar else 0))

    def update_range(self):
        rows = (self.bars + self.columns() - 1) // self.columns()
        self.verticalScrollBar().setRange(0, max(0, rows * self.row_height() + 12 - self.viewport().height()))
        self.verticalScrollBar().setPageStep(self.viewport().height())

    def set_score(self, score: Score | None, bars: int, selected: int, harmony: Harmony | None = None,
                  *, duration: float = 0, show_tab: bool = False, lyrics: Lyrics | None = None):
        self.score, self.bars, self.selected, self.harmony = score, bars, selected, harmony
        self.tabs = tablature_bars(score, harmony, duration) if show_tab and score and harmony else None
        self.words_by_bar = lyric_bars(score, lyrics, duration or float("inf")) if score else {}
        self.bars = max(self.bars, max(self.words_by_bar, default=-1) + 1)
        self.update_range()
        self.viewport().update()

    def set_playhead(self, seconds: float | None):
        tick = max(0, self.score.tick_at(seconds)) if self.score and seconds is not None else None
        if tick == self.play_tick:
            return
        self.play_tick = tick
        if tick is not None:
            self.reveal(min(self.bars - 1, int(tick // self.score.bar_ticks)))
        self.viewport().update()

    def set_active_word(self, source_s: float | None):
        if source_s != self.active_word:
            self.active_word = source_s
            self.viewport().update()

    def reveal(self, bar: int):
        height = self.row_height()
        top = (bar // self.columns()) * height
        scrollbar = self.verticalScrollBar()
        if top < scrollbar.value() or top + height + 4 > scrollbar.value() + self.viewport().height():
            scrollbar.setValue(top)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_range()

    def paintEvent(self, event):
        painter = QPainter(self.viewport())
        painter.fillRect(self.viewport().rect(), QColor("#f5f7fa"))
        if not self.score:
            return
        columns = self.columns()
        height = self.row_height()
        width = (self.viewport().width() - 12) / columns
        offset = self.verticalScrollBar().value()
        first_row = offset // height
        last_row = (offset + self.viewport().height()) // height + 1
        for bar in range(first_row * columns, min(self.bars, last_row * columns)):
            tick = self.play_tick
            playing = tick is not None and int(tick // self.score.bar_ticks) == bar
            draw_measure(painter, QRectF(7 + width * (bar % columns), 7 + height * (bar // columns) - offset,
                                         width - 9, height - 10), self.score, bar, bar == self.selected, True,
                         harmony=self.harmony, tab=self.tabs.get(bar, []) if self.tabs is not None else None,
                         lyrics=self.words_by_bar.get(bar, []) if self.words_by_bar else None,
                         play_tick=tick if playing else None, active_word=self.active_word)

    def mousePressEvent(self, event):
        x, y = event.position().x(), event.position().y()
        columns = self.columns()
        cell_width = (self.viewport().width() - 12) / columns
        index = int(x / cell_width) + int((y + self.verticalScrollBar().value()) / self.row_height()) * columns
        if 0 <= index < self.bars:
            self.on_select(index)
