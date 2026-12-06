"""Numbered notation shared by the score editor and the PDF renderer."""

from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen
from PySide6.QtWidgets import QAbstractScrollArea

from bapu.score import GRID, Score, TPQ

KEY_NAMES = ("C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
TONES = ("1", "♭2", "2", "♭3", "3", "4", "♯4", "5", "♭6", "6", "♭7", "7")
LENGTHS = (TPQ * 4, TPQ * 3, TPQ * 2, TPQ * 3 // 2, TPQ, TPQ * 3 // 4, TPQ // 2, TPQ * 3 // 8, GRID)
INK = QColor("#1e293b")
MUTED = QColor("#526177")
ACCENT = QColor("#304d9b")


@dataclass(frozen=True)
class Symbol:
    tick: int
    duration: int
    pitch: int | None
    tie_in: bool = False
    tie_out: bool = False
    edited: bool = False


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


def draw_measure(painter: QPainter, rect: QRectF, score: Score, bar: int, selected=False, show_edits=False) -> None:
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.left(), rect.top())
    painter.scale(rect.width() / 400, rect.height() / 102)
    painter.setPen(QPen(QColor("#d5dfe9"), 1))
    painter.setBrush(QColor("#eaf0ff") if selected else QColor("#ffffff"))
    painter.drawRoundedRect(QRectF(1, 1, 398, 100), 8, 8)
    painter.setPen(ACCENT if selected else MUTED)
    painter.setFont(notation_font(12, QFont.Weight.DemiBold))
    painter.drawText(QRectF(12, 5, 58, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{bar + 1:02d}")

    beginning, width = 16, 368
    center = 54
    events = symbols(score, bar)
    units = [max(GRID, event.duration) for event in events]
    unit_total = sum(units)
    # Give short symbols room on paper and allocate the rest in duration order.
    cell_min = min(17, width / len(events) * 0.72)
    flexible = width - cell_min * len(events)
    for event, unit in zip(events, units):
        cell_width = cell_min + flexible * unit / unit_total
        color = ACCENT if show_edits and event.edited else INK
        painter.setBrush(color)
        painter.setPen(QPen(color, 1.3))
        size = max(9, min(19, cell_width - 3))
        painter.setFont(notation_font(int(size), QFont.Weight.DemiBold))
        if event.pitch is None:
            tone, octave = "0", 0
        else:
            octave, tone_index = divmod(event.pitch - (60 + score.key_pc), 12)
            tone = TONES[tone_index]
        left_center = beginning + (min(cell_width, 25) / 2)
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
            x = beginning + (index + 1) * cell_width / (dashes + 1)
            painter.drawRect(QRectF(x, center, min(12, cell_width / (dashes + 1) * 0.6), 1))
        if dotted:
            x = beginning + cell_width - 4 if dashes else left_center + size * 0.46
            painter.drawEllipse(QRectF(x, center + 1, 2, 2))
        for index in range(abs(octave)):
            y = center - 17 - index * 3 if octave > 0 else center + 16 + underlines * 3 + index * 3
            painter.drawEllipse(QRectF(left_center - 1, y, 2, 2))
        if event.tie_out or event.tie_in:
            path = QPainterPath()
            if event.tie_in:
                path.moveTo(beginning, center - 19)
                path.quadTo((beginning + left_center) / 2, center - 28, left_center, center - 24)
            if event.tie_out:
                path.moveTo(left_center, center - 24)
                path.quadTo(beginning + cell_width * 0.7, center - 30, beginning + cell_width, center - 19)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        beginning += cell_width
    painter.restore()


def write_pdf(score: Score, title: str, bars: int, path: Path) -> None:
    score.validate()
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
            rows = int((page_height - 96) / 69)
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
                meta = f"1 = {KEY_NAMES[score.key_pc]}   ·   {score.numerator}/{score.denominator}   ·   ♩ = {score.bpm:g}   ·   {status}"
                painter.drawText(0, 46, meta)
                for index in range(min(per_page, bars - start)):
                    draw_measure(painter, QRectF((index % 2) * 279, 62 + (index // 2) * 69, 271, 64),
                                 score, start + index)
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
        self.bars = 0
        self.selected = 0
        self.on_select = on_select
        self.setMinimumHeight(230)
        self.verticalScrollBar().valueChanged.connect(lambda _: self.viewport().update())

    def sizeHint(self):
        return QSize(620, 370)

    def columns(self):
        return max(1, min(3, self.viewport().width() // 270))

    def update_range(self):
        rows = (self.bars + self.columns() - 1) // self.columns()
        self.verticalScrollBar().setRange(0, max(0, rows * 112 + 12 - self.viewport().height()))
        self.verticalScrollBar().setPageStep(self.viewport().height())

    def set_score(self, score: Score | None, bars: int, selected: int):
        self.score, self.bars, self.selected = score, bars, selected
        self.update_range()
        self.viewport().update()

    def reveal(self, bar: int):
        top = (bar // self.columns()) * 112
        scrollbar = self.verticalScrollBar()
        if top < scrollbar.value() or top + 116 > scrollbar.value() + self.viewport().height():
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
        width = (self.viewport().width() - 12) / columns
        offset = self.verticalScrollBar().value()
        first_row = offset // 112
        last_row = (offset + self.viewport().height()) // 112 + 1
        for bar in range(first_row * columns, min(self.bars, last_row * columns)):
            draw_measure(painter, QRectF(7 + width * (bar % columns), 7 + 112 * (bar // columns) - offset,
                                         width - 9, 102), self.score, bar, bar == self.selected, True)

    def mousePressEvent(self, event):
        x, y = event.position().x(), event.position().y()
        columns = self.columns()
        cell_width = (self.viewport().width() - 12) / columns
        index = int(x / cell_width) + int((y + self.verticalScrollBar().value()) / 112) * columns
        if 0 <= index < self.bars:
            self.on_select(index)
