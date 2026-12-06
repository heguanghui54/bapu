"""Desktop workflow for importing, listening, correcting, and exporting scores."""

from __future__ import annotations

from dataclasses import asdict, replace
from html import escape
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from PySide6.QtCore import QEvent, QProcess, QSettings, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSlider, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMainWindow,
    QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from bapu import __version__
from bapu.audio import AUDIO_FILTER, AUDIO_SUFFIXES, INSTRUMENTS, RELEASE_SECONDS
from bapu.guitar import tablature_bars
from bapu.harmony import key_name, read_tsv
from bapu.lyrics import read_lyrics
from bapu.models import ANALYSIS_MODELS, HARMONY_MODELS, SEPARATION_MODELS, cache_dir, selected_models
from bapu.notation import KEY_NAMES, PITCH_NAMES, ScoreBoard, write_pdf
from bapu.project import MIX, TRACK_LABELS, Project, Track, atomic_write, load, save, score_from_dict
from bapu.score import GRID, TPQ, Note, Score, write_midi
from bapu.separation import MODES

STYLE = """
QMainWindow, QWidget#workspace { background: #f5f7fa; color: #1e293b; }
QWidget { color: #1e293b; font-size: 13px; }
QFrame#top, QFrame#inspector, QFrame#empty { background: white; border: 1px solid #dce3ed; border-radius: 12px; }
QLabel#brand { color: #253e85; font-size: 24px; font-weight: 700; }
QLabel#title { color: #1e293b; font-size: 23px; font-weight: 700; }
QLabel#section { color: #1e293b; font-size: 16px; font-weight: 650; }
QLabel#quiet { color: #526177; }
QLabel#vocal_lyrics { color: #334155; font-size: 16px; padding: 3px 0; }
QLabel#draft { color: #744724; background: #fbebda; border-radius: 5px; padding: 4px 8px; }
QPushButton { min-height: 30px; padding: 3px 11px; background: #ffffff; border: 1px solid #cbd5e1;
              border-radius: 6px; }
QPushButton:hover { background: #edf2ff; border-color: #8194ca; }
QPushButton:focus { border: 2px solid #5770bb; }
QPushButton:disabled { color: #778396; border-color: #dce3ed; background: #f2f4f7; }
QPushButton#primary { color: white; background: #304d9b; border-color: #304d9b; font-weight: 650; }
QPushButton#primary:hover { background: #253e85; }
QPushButton#primary:disabled { color: #ffffff; background: #8895b1; border-color: #8895b1; }
QTableWidget { background: white; border: 1px solid #dce3ed; border-radius: 6px; }
QHeaderView::section { background: #f5f7fa; color: #526177; padding: 5px; border: none; }
QAbstractScrollArea { border: none; }
QProgressBar { background: #e5ebf5; border: none; border-radius: 4px; min-height: 7px; max-height: 7px; }
QProgressBar::chunk { background: #4464b0; border-radius: 4px; }
QSpinBox, QDoubleSpinBox, QComboBox { min-height: 27px; }
"""
STEM_PLAYBACK = "分轨混听"
GUITAR_PLAYBACK = "吉他伴奏"
DUET_PLAYBACK = "主旋律＋吉他"
TAB_PLAYBACK = "吉他六线谱"
TAB_DUET_PLAYBACK = "主旋律＋六线谱"
ARRANGEMENT_SOURCES = (GUITAR_PLAYBACK, DUET_PLAYBACK, TAB_PLAYBACK, TAB_DUET_PLAYBACK)
VOCAL_SOURCES = {
    "人声＋吉他六线谱": ("tab", False),
    "人声＋吉他扫弦": ("strum", False),
    "人声＋简谱导唱": (None, True),
    "人声＋简谱＋吉他六线谱": ("tab", True),
    "人声＋歌词": (None, False),
}


def label(message: str, style="", wrap=False):
    widget = QLabel(message)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(style)
    widget.setWordWrap(wrap)
    return widget


def button(message: str, action, primary=False):
    widget = QPushButton(message)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(action)
    return widget


def clock(seconds: float) -> str:
    duration = max(0, round(seconds))
    return f"{duration // 60:02d}:{duration % 60:02d}"


def decimal_spin(low, high, value, step=0.05, digits=2):
    widget = QDoubleSpinBox()
    widget.setDecimals(digits)
    widget.setRange(low, high)
    widget.setSingleStep(step)
    widget.setValue(value)
    return widget


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("扒谱 Bapu")
        self.setAcceptDrops(True)
        self.setMinimumSize(940, 660)
        self.resize(1190, 770)
        self.settings = QSettings("Bapu", "Bapu")
        self.model_paths = self.settings.value("model_paths", [], type=list)
        self.models = {}
        self.project: Project | None = None
        self.dirty = False
        self.bar = 0
        self.process: QProcess | None = None
        self.temporary: TemporaryDirectory | None = None
        self.track_workspace: TemporaryDirectory | None = None
        self.source_workspace: TemporaryDirectory | None = None
        self.job_kind = ""
        self.job_done = None
        self.cancelled = False
        self.playing = False
        self.playback_source = "原音"
        self.full_playback = None
        self.stem_mixer = None
        self.stem_choices = {}
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self.setup_ui()
        self.refresh()
        QTimer.singleShot(0, self.scan_models)

    @property
    def score(self) -> Score | None:
        return self.project.active_score if self.project else None

    @property
    def track_label(self) -> str:
        return TRACK_LABELS[self.project.active_track if self.project else MIX]

    @property
    def score_lyrics(self):
        if self.project and self.project.active_track in (MIX, "vocals"):
            return self.project.lyrics
        return None

    @property
    def vocal_score(self):
        if self.project:
            vocal = self.project.tracks.get("vocals")
            return (vocal.score if vocal else None) or self.score or self.project.score
        return None

    def setup_ui(self):
        workspace = QWidget(objectName="workspace")
        outer = QVBoxLayout(workspace)
        outer.setContentsMargins(18, 15, 18, 12)
        outer.setSpacing(12)
        self.setCentralWidget(workspace)

        top = QFrame(objectName="top")
        header = QHBoxLayout(top)
        header.setContentsMargins(15, 9, 11, 9)
        header.setSpacing(8)
        header.addWidget(label("扒谱", "brand"))
        header.addStretch()
        self.import_button = button("导入音频", self.choose_audio)
        self.open_button = button("打开项目", self.choose_project)
        self.save_button = button("保存项目", self.save_project)
        self.export_button = QPushButton("导出")
        export_menu = QMenu(self.export_button)
        export_menu.addAction("导出 MIDI…", lambda: self.export("mid"))
        export_menu.addAction("导出简谱 PDF…", lambda: self.export("pdf"))
        self.tab_export_action = export_menu.addAction("导出含吉他六线谱的 PDF…", lambda: self.export("pdf", tablature=True))
        self.export_button.setMenu(export_menu)
        for widget in (self.import_button, self.open_button, self.save_button, self.export_button):
            header.addWidget(widget)
        self.models_button = button("模型", lambda: self.scan_models(self.model_dialog, model_ids=None))
        header.addWidget(self.models_button)
        outer.addWidget(top)

        self.content = QStackedWidget()
        outer.addWidget(self.content, 1)
        empty = QFrame(objectName="empty")
        empty_layout = QVBoxLayout(empty)
        empty_layout.setContentsMargins(36, 24, 36, 24)
        empty_layout.addStretch()
        empty_layout.addWidget(label("导入一首歌", "title"), alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addWidget(label("拖入 MP3、FLAC、WAV 或 MP4，或选择文件开始扒谱。", "quiet"),
                               alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addSpacing(12)
        empty_layout.addWidget(button("选择音频", self.choose_audio, True), alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch()
        self.content.addWidget(empty)

        editor = QWidget()
        editor_layout = QVBoxLayout(editor)
        editor_layout.setContentsMargins(0, 3, 0, 0)
        editor_layout.setSpacing(10)
        title_row = QHBoxLayout()
        self.file_title = label("", "title")
        title_row.addWidget(self.file_title, 1)
        self.review_badge = label("待校对", "draft")
        title_row.addWidget(self.review_badge)
        self.separate_button = button("分轨…", self.start_separation)
        title_row.addWidget(self.separate_button)
        self.analyze_button = button("分析旋律与节拍", self.start_analysis, True)
        title_row.addWidget(self.analyze_button)
        self.harmony_button = QPushButton("和弦")
        harmony_menu = QMenu(self.harmony_button)
        harmony_menu.addAction("从原始混音识别和弦与调性…", self.start_harmony)
        harmony_menu.addAction("导入 SheetSage2 和弦时间轴…", self.import_harmony)
        self.harmony_button.setMenu(harmony_menu)
        title_row.addWidget(self.harmony_button)
        self.lyrics_button = QPushButton("歌词")
        lyrics_menu = QMenu(self.lyrics_button)
        lyrics_menu.addAction("导入歌词时间轴…", self.import_lyrics)
        self.lyric_offset_action = lyrics_menu.addAction("校准歌词时间…", self.adjust_lyric_offset)
        self.remove_lyrics_action = lyrics_menu.addAction("移除歌词时间轴", self.remove_lyrics)
        self.lyrics_button.setMenu(lyrics_menu)
        title_row.addWidget(self.lyrics_button)
        editor_layout.addLayout(title_row)

        play_row = QHBoxLayout()
        play_row.addWidget(label("音轨"))
        self.tracks = QComboBox()
        self.tracks.setAccessibleName("当前音轨")
        self.tracks.currentIndexChanged.connect(self.select_track)
        play_row.addWidget(self.tracks)
        self.full_play = button("播放全曲原音", self.play_recording)
        play_row.addWidget(self.full_play)
        self.full_melody = button("播放全曲简谱", self.play_melody)
        play_row.addWidget(self.full_melody)
        self.guitar_play = QPushButton("吉他试听")
        guitar_menu = QMenu(self.guitar_play)
        guitar_menu.addAction("单独播放吉他伴奏", self.play_guitar)
        self.duet_action = guitar_menu.addAction("播放主旋律＋吉他", lambda: self.play_guitar(melody=True))
        guitar_menu.addSeparator()
        guitar_menu.addAction("演奏吉他六线谱", lambda: self.play_guitar(tablature=True))
        self.tab_duet_action = guitar_menu.addAction(
            "播放主旋律＋吉他六线谱", lambda: self.play_guitar(melody=True, tablature=True)
        )
        self.guitar_play.setMenu(guitar_menu)
        play_row.addWidget(self.guitar_play)
        self.instrument = QComboBox()
        self.instrument.setAccessibleName("简谱演奏乐器")
        self.instrument.setToolTip("选择简谱演奏音色")
        for program, name in INSTRUMENTS.items():
            self.instrument.addItem(name, program)
        index = self.instrument.findData(self.settings.value("instrument", 0, type=int))
        self.instrument.setCurrentIndex(max(index, 0))
        self.instrument.currentIndexChanged.connect(self.change_instrument)
        play_row.addWidget(self.instrument)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setAccessibleName("全曲播放位置")
        self.seek.valueChanged.connect(self.seek_changed)
        self.seek.sliderReleased.connect(self.seek_playback)
        self.seek.actionTriggered.connect(self.seek_action)
        play_row.addWidget(self.seek, 1)
        self.time = label("00:00 / 00:00", "quiet")
        play_row.addWidget(self.time)
        self.stop_button = button("停止", self.stop_audio)
        play_row.addWidget(self.stop_button)
        editor_layout.addLayout(play_row)

        self.stem_controls = QWidget()
        stem_row = QHBoxLayout(self.stem_controls)
        stem_row.setContentsMargins(0, 0, 0, 0)
        self.stem_play = button("播放分轨", self.play_stems)
        self.stem_play.setToolTip("从当前播放位置同步播放勾选的音轨")
        stem_row.addWidget(self.stem_play)
        self.vocal_play = QPushButton("人声＋吉他六线谱")
        self.vocal_play.setToolTip("分离人声、谱面伴奏与歌词共用播放位置")
        vocal_menu = QMenu(self.vocal_play)
        self.vocal_actions = {name: vocal_menu.addAction(name, lambda _checked=False, source=name: self.play_vocal(source))
                              for name in VOCAL_SOURCES}
        mode_group = QActionGroup(vocal_menu)
        mode_group.setExclusive(True)
        for action in self.vocal_actions.values():
            action.setCheckable(True)
            mode_group.addAction(action)
        self.vocal_play.setMenu(vocal_menu)
        stem_row.addWidget(self.vocal_play)
        self.accompaniment_controls = QWidget()
        accompaniment_row = QHBoxLayout(self.accompaniment_controls)
        accompaniment_row.setContentsMargins(2, 0, 2, 0)
        accompaniment_row.addWidget(label("伴奏音量"))
        self.accompaniment_volume = QSpinBox()
        self.accompaniment_volume.setRange(0, 200)
        self.accompaniment_volume.setSingleStep(10)
        self.accompaniment_volume.setSuffix(" %")
        self.accompaniment_volume.setAccessibleName("谱面伴奏音量")
        self.accompaniment_volume.setValue(self.settings.value("accompaniment_volume", 100, type=int))
        self.accompaniment_volume.valueChanged.connect(self.change_accompaniment_volume)
        accompaniment_row.addWidget(self.accompaniment_volume)
        stem_row.addWidget(self.accompaniment_controls)
        stem_row.addWidget(button("全选", lambda: self.choose_stems(set(self.stem_choices))))
        self.stem_solo = button("独听当前", lambda: self.choose_stems({self.project.active_track}))
        stem_row.addWidget(self.stem_solo)
        stem_list = QWidget()
        self.stem_layout = QHBoxLayout(stem_list)
        self.stem_layout.setContentsMargins(6, 0, 6, 0)
        self.stem_layout.addStretch()
        stem_scroll = QScrollArea()
        stem_scroll.setWidgetResizable(True)
        stem_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        stem_scroll.setFixedHeight(40)
        stem_scroll.setWidget(stem_list)
        stem_row.addWidget(stem_scroll, 1)
        editor_layout.addWidget(self.stem_controls)
        self.lyric_line = label("", "vocal_lyrics", True)
        self.lyric_line.setTextFormat(Qt.TextFormat.RichText)
        self.lyric_line.setAccessibleName("同步歌词")
        editor_layout.addWidget(self.lyric_line)

        self.empty_score = QFrame(objectName="empty")
        no_score = QVBoxLayout(self.empty_score)
        no_score.addStretch()
        no_score.addWidget(label("生成主旋律草稿", "section"), alignment=Qt.AlignmentFlag.AlignHCenter)
        no_score.addWidget(label("分析完成后，按小节对照原音并编辑简谱。", "quiet"),
                           alignment=Qt.AlignmentFlag.AlignHCenter)
        no_score.addWidget(button("手动建谱", self.make_blank), alignment=Qt.AlignmentFlag.AlignHCenter)
        no_score.addStretch()
        self.score_area = QStackedWidget()
        self.score_area.addWidget(self.empty_score)
        editor_layout.addWidget(self.score_area, 1)

        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)
        left = QWidget()
        score_layout = QVBoxLayout(left)
        score_layout.setContentsMargins(0, 1, 5, 0)
        self.score_header = label("", "section")
        score_layout.addWidget(self.score_header)
        self.timing = label("", "quiet")
        score_layout.addWidget(self.timing)
        self.follow_score = QCheckBox("谱面跟随播放")
        self.follow_score.setChecked(True)
        self.follow_score.toggled.connect(self.follow_toggled)
        score_options = QHBoxLayout()
        score_options.addWidget(self.follow_score)
        self.show_tab = QCheckBox("显示吉他六线谱")
        self.show_tab.setChecked(True)
        self.show_tab.toggled.connect(self.update_tablature)
        score_options.addWidget(self.show_tab)
        score_options.addStretch()
        score_layout.addLayout(score_options)
        self.board = ScoreBoard(self.select_bar)
        score_layout.addWidget(self.board, 1)
        navigation = QHBoxLayout()
        self.prev = button("上一小节", lambda: self.select_bar(self.bar - 1))
        self.next = button("下一小节", lambda: self.select_bar(self.bar + 1))
        self.bar_number = QSpinBox()
        self.bar_number.setAccessibleName("当前小节")
        self.bar_number.valueChanged.connect(lambda index: self.select_bar(index - 1))
        navigation.addWidget(self.prev)
        navigation.addWidget(self.bar_number)
        self.bar_total = label("", "quiet")
        navigation.addWidget(self.bar_total)
        navigation.addWidget(self.next)
        navigation.addStretch()
        self.settings_button = button("速度和小节设置", self.edit_grid)
        navigation.addWidget(self.settings_button)
        score_layout.addLayout(navigation)
        splitter.addWidget(left)

        inspector = QFrame(objectName="inspector")
        inspector.setMinimumWidth(330)
        right = QVBoxLayout(inspector)
        right.setContentsMargins(12, 12, 12, 12)
        self.bar_title = label("", "section")
        right.addWidget(self.bar_title)
        self.bar_times = label("", "quiet")
        right.addWidget(self.bar_times)
        auditions = QHBoxLayout()
        self.bar_original = button("试听本节原音", lambda: self.play_recording(bar_only=True))
        self.bar_melody = button("试听本节简谱", lambda: self.play_melody(bar_only=True))
        auditions.addWidget(self.bar_original)
        auditions.addWidget(self.bar_melody)
        right.addLayout(auditions)
        self.notes = QTableWidget(0, 4)
        self.notes.setHorizontalHeaderLabels(["音高", "起拍", "时值", "来源"])
        self.notes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.notes.verticalHeader().hide()
        self.notes.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.notes.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.notes.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.notes.doubleClicked.connect(lambda _: self.edit_note())
        self.notes.itemSelectionChanged.connect(self.update_note_actions)
        right.addWidget(self.notes, 1)
        edit_row = QHBoxLayout()
        self.add_note = button("添加", lambda: self.edit_note(add=True))
        self.change_note = button("编辑", self.edit_note)
        self.remove_note = button("删除", self.delete_note)
        for widget in (self.add_note, self.change_note, self.remove_note):
            edit_row.addWidget(widget)
        right.addLayout(edit_row)
        self.verified = QCheckBox("我已完成这首曲目的校对")
        self.verified.toggled.connect(self.set_verified)
        right.addWidget(self.verified)
        splitter.addWidget(inspector)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([760, 340])
        self.score_area.addWidget(splitter)
        self.content.addWidget(editor)

        status = QHBoxLayout()
        self.status = label("", "quiet", True)
        status.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumWidth(130)
        status.addWidget(self.progress)
        self.cancel = button("取消", self.cancel_job)
        status.addWidget(self.cancel)
        self.model_status = label("", "quiet")
        status.addWidget(self.model_status)
        outer.addLayout(status)

        file_menu = self.menuBar().addMenu("文件")
        for title, callback, shortcut in (
            ("导入音频…", self.choose_audio, QKeySequence.StandardKey.New),
            ("打开项目…", self.choose_project, QKeySequence.StandardKey.Open),
            ("保存项目", self.save_project, QKeySequence.StandardKey.Save),
            ("另存项目…", lambda: self.save_project(save_as=True), QKeySequence.StandardKey.SaveAs),
        ):
            action = QAction(title, self)
            action.triggered.connect(callback)
            action.setShortcut(shortcut)
            file_menu.addAction(action)

    def busy(self) -> bool:
        return self.process is not None

    def refresh(self):
        self.content.setCurrentIndex(int(self.project is not None))
        self.score_area.setCurrentIndex(int(self.score is not None))
        self.import_button.setEnabled(not self.busy())
        self.open_button.setEnabled(not self.busy())
        self.save_button.setEnabled(bool(self.project))
        self.export_button.setEnabled(bool(self.score and (self.score.notes or self.project.harmony)))
        self.models_button.setEnabled(not self.busy())
        self.separate_button.setEnabled(bool(self.project) and not self.busy())
        self.analyze_button.setEnabled(bool(self.project) and not self.busy())
        self.harmony_button.setEnabled(bool(self.project) and not self.busy())
        self.lyrics_button.setEnabled(bool(self.project) and not self.busy())
        self.remove_lyrics_action.setEnabled(bool(self.project and self.project.lyrics))
        self.lyric_offset_action.setEnabled(bool(self.project and self.project.lyrics))
        self.tracks.setEnabled(not self.busy())
        editing = self.job_kind not in ("analyze", "separate") or not self.busy()
        self.notes.setEnabled(editing)
        self.verified.setEnabled(editing)
        self.settings_button.setEnabled(editing)
        self.add_note.setEnabled(editing)
        self.update_note_actions()
        self.cancel.setVisible(self.busy())
        self.progress.setVisible(self.busy())
        self.stop_button.setEnabled(self.playing)
        self.model_status.setText(f"分析模型 {sum(name in self.models for name in ANALYSIS_MODELS)} / {len(ANALYSIS_MODELS)}")
        title = self.project.title if self.project else ""
        self.setWindowTitle(("• " if self.dirty else "") + (title + "  ·  " if title else "") + "扒谱 Bapu")
        if not self.project:
            return
        self.file_title.setText(title)
        self.file_title.setToolTip(title)
        self.refresh_stems()
        names = (MIX, *self.project.tracks)
        self.tracks.blockSignals(True)
        if tuple(self.tracks.itemData(i) for i in range(self.tracks.count())) != names:
            self.tracks.clear()
            for name in names:
                self.tracks.addItem(TRACK_LABELS[name], name)
        self.tracks.setCurrentIndex(self.tracks.findData(self.project.active_track))
        self.tracks.blockSignals(False)
        original = self.project.active_track == MIX
        self.analyze_button.setText("分析旋律与节拍" if original else "生成音轨简谱")
        self.full_play.setText("播放全曲原音" if original else "播放全曲音轨")
        self.bar_original.setText("试听本节原音" if original else "试听本节音轨")
        self.full_melody.setEnabled(bool(self.score and self.score.notes))
        self.guitar_play.setVisible(bool(self.score and self.project.harmony))
        self.duet_action.setEnabled(bool(self.score and self.score.notes))
        self.tab_duet_action.setEnabled(bool(self.score and self.score.notes))
        self.show_tab.setVisible(bool(self.score and self.project.harmony))
        self.tab_export_action.setEnabled(bool(self.score and self.project.harmony))
        self.refresh_vocal_modes()
        self.update_timeline()
        self.review_badge.setVisible(bool(self.score))
        if self.score:
            score = self.score
            self.review_badge.setText("已校对" if score.verified else "待校对")
            harmony = self.project.harmony
            self.update_score_header()
            timing = score.timing_label + (" · SheetSage2 和弦与调性" if harmony else "")
            self.timing.setText(timing)
            self.render_bar()

    def render_bar(self):
        score = self.score
        bars = score.bar_count(self.project.duration)
        self.bar = min(max(0, self.bar), bars - 1)
        self.bar_number.blockSignals(True)
        self.bar_number.setRange(1, bars)
        self.bar_number.setValue(self.bar + 1)
        self.bar_number.blockSignals(False)
        self.bar_total.setText(f"/ {bars}")
        self.prev.setEnabled(self.bar > 0)
        self.next.setEnabled(self.bar < bars - 1)
        self.board.set_score(score, bars, self.bar, self.project.harmony, duration=self.project.duration,
                             show_tab=self.show_tab.isChecked(), lyrics=self.score_lyrics)
        self.bar_title.setText(f"第 {self.bar + 1} 小节")
        first = score.audio_time(self.bar * score.bar_ticks)
        last = score.audio_time((self.bar + 1) * score.bar_ticks)
        self.bar_times.setText(f"{self.track_label} {max(0, first):.2f}–{min(max(0, last), self.project.duration):.2f} 秒"
                               if last > 0 and first < self.project.duration else "此小节在音轨范围之外")
        self.bar_original.setEnabled(last > 0 and first < self.project.duration)
        self.visible_notes = score.notes_in_bar(self.bar)
        self.bar_melody.setEnabled(bool(self.visible_notes))
        selected = self.notes.currentRow()
        self.notes.setRowCount(len(self.visible_notes))
        for index, note in enumerate(self.visible_notes):
            position = (note.start - self.bar * score.bar_ticks) / score.beat_ticks + 1
            pitch = f"{PITCH_NAMES[note.pitch % 12]}{note.pitch // 12 - 1}"
            source = "已编辑" if note.edited else "自动"
            for column, text in enumerate((pitch, f"{position:g}" if position >= 1 else "延续",
                                            f"{note.length / score.beat_ticks:g}", source)):
                item = QTableWidgetItem(text)
                if note.source_start is not None:
                    item.setToolTip(f"{self.track_label} {note.source_start:.2f}–{note.source_end:.2f} 秒")
                self.notes.setItem(index, column, item)
        if 0 <= selected < len(self.visible_notes):
            self.notes.selectRow(selected)
        self.verified.blockSignals(True)
        self.verified.setChecked(score.verified)
        self.verified.blockSignals(False)
        self.update_note_actions()

    def update_note_actions(self):
        active = self.notes.isEnabled() and bool(self.notes.selectedItems())
        self.change_note.setEnabled(active)
        self.remove_note.setEnabled(active)

    def select_bar(self, index):
        if self.score:
            self.bar = index
            self.notes.clearSelection()
            self.render_bar()
            self.update_score_header()
            self.board.reveal(self.bar)

    def update_score_header(self, seconds=None):
        score = self.score
        if not score:
            return
        harmony = self.project.harmony
        position = score.audio_time(self.bar * score.bar_ticks) if seconds is None else seconds
        tonic = harmony.tonic_at(position) if harmony else score.key_pc
        key = f"  ·  {key_name(harmony.key_at(position))}" if harmony else ""
        self.score_header.setText(f"简谱    1 = {KEY_NAMES[tonic]}    {score.numerator}/{score.denominator}    ♩ = {score.bpm:g}{key}")

    def follow_toggled(self, enabled):
        seconds = self.stem_mixer.audible_position if enabled and self.stem_mixer else None
        self.follow_at(seconds)

    def update_tablature(self):
        if self.score:
            self.render_bar()
            self.board.reveal(self.bar)

    def follow_at(self, seconds):
        if self.follow_score.isChecked() and self.score:
            self.board.set_playhead(seconds)
            self.update_score_header(seconds)
        else:
            self.board.set_playhead(None)
            self.update_score_header()

    def launch(self, kind, callback, **payload):
        if self.busy():
            return
        process = QProcess(self)
        cache = cache_dir()
        try:
            if kind == "download":
                cache.mkdir(parents=True, exist_ok=True)
            self.temporary = TemporaryDirectory(prefix=".bapu-job-", dir=cache if kind == "download" else None)
            request = Path(self.temporary.name) / "request.json"
            request.write_text(json.dumps({"kind": kind, "owner_pid": os.getpid(), **payload}, ensure_ascii=False),
                               encoding="utf-8")
        except OSError as exc:
            process.deleteLater()
            self.show_error("无法启动任务", exc)
            return
        running_module = [] if getattr(sys, "frozen", False) else ["-m", "bapu"]
        self.begin_job(process, kind, callback, sys.executable, [*running_module, "--bapu-job", str(request)])

    def begin_job(self, process, kind, callback, program, arguments):
        self.process, self.job_kind, self.job_done, self.cancelled = process, kind, callback, False
        self.progress.setRange(0, 0 if kind == "harmony" else 100)
        self.progress.setValue(0)
        self.status.setText("SheetSage2 正在分析原始混音…" if kind == "harmony" else "正在启动…")
        process.finished.connect(self.finish_job)
        process.errorOccurred.connect(self.process_error)
        process.start(program, arguments)
        self.refresh()

    def scan_models(self, after=None, *, model_ids=ANALYSIS_MODELS):
        if self.busy():
            return

        def ready(result):
            for model in selected_models(model_ids):
                self.models.pop(model.id, None)
            self.models.update(result)
            self.status.setText("本机模型已扫描，可使用已有模型或按需下载。")
            self.refresh()
            if after:
                after()

        self.launch("models", ready, cache=str(cache_dir()), paths=self.model_paths, model_ids=model_ids)

    def process_error(self, code):
        if code == QProcess.ProcessError.FailedToStart:
            self.finish_job(1)

    def poll(self):
        if self.process and self.temporary:
            data = self.job_status()
            if "message" in data:
                self.progress.setValue(data.get("progress", 0))
                self.status.setText(data["message"])
        if self.stem_mixer is not None:
            self.poll_stems()
        elif self.playing:
            import sounddevice as sd

            stream = sd.get_stream()
            active = stream is not None and stream.active
            if self.full_playback is not None and not self.seek.isSliderDown():
                started, first, last = self.full_playback
                position = min(last, first + monotonic() - started) if active else last
                self.seek.setValue(round(position * 10))
                if self.playback_source != "简谱":
                    self.follow_at(position)
            if not active:
                self.playing = False
                self.full_playback = None
                self.follow_at(None)
                self.stop_button.setEnabled(False)
                if not self.busy():
                    self.status.setText("播放结束")

    def job_status(self):
        try:
            return json.loads((Path(self.temporary.name) / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, AttributeError):
            return {}

    def finish_job(self, exit_code, *_):
        if not self.process:
            return
        data = self.job_status()
        process, callback, staging = self.process, self.job_done, self.temporary
        diagnostic = bytes(process.readAllStandardError()).decode(errors="replace").strip()
        self.process = self.job_done = None
        self.temporary = None
        process.deleteLater()
        try:
            if self.cancelled:
                self.status.setText("已取消任务")
            elif exit_code == 0 and self.job_kind == "harmony":
                callback(Path(staging.name) / "harmony.tsv")
            elif exit_code == 0 and "result" in data:
                callback(data["result"])
            else:
                detail = data.get("error", diagnostic[-650:] or "后台进程意外退出")
                self.show_error("任务失败", detail)
        except (OSError, ValueError) as exc:
            self.show_error("无法读取任务结果", exc)
        finally:
            staging.cleanup()
        self.refresh()

    def cancel_job(self):
        if self.process:
            self.cancelled = True
            self.process.kill()

    def show_error(self, title, exception):
        self.status.setText(f"{title} · {exception}")
        box = QMessageBox(QMessageBox.Icon.Warning, title, str(exception), parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.exec()

    def model_dialog(self, after=None, *, model_ids=None):
        if self.busy():
            self.status.setText("任务执行中，结束后可管理模型。")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("本机模型")
        dialog.setMinimumWidth(570)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label("本机模型", "section"))
        layout.addWidget(label("软件会自动查找本机权重。也可指定文件或目录，共用原位置的模型。", "quiet", True))
        pending = []
        for model in selected_models(model_ids):
            path = self.models.get(model.id)
            status = "可用" if path else "缺失"
            mb = model.size / 1_000_000
            row = QHBoxLayout()
            row.addWidget(label(f"{model.name} · {status} · {mb:.1f} MB"), 1)
            if not path:
                row.addWidget(button("下载安装", lambda _checked=False, model_id=model.id:
                                     (pending.append((model_id,)), dialog.accept()), True))
            layout.addLayout(row)
            layout.addWidget(label(f"{model.purpose} · {model.license}", "quiet"))
            if path:
                layout.addWidget(label(path, "quiet", True))
            else:
                link = QLabel(f'<a href="{model.source}">上游来源</a>')
                link.setOpenExternalLinks(True)
                layout.addWidget(link)
        actions = QHBoxLayout()

        def choose(directory):
            path = (QFileDialog.getExistingDirectory(dialog, "选择现有模型目录") if directory else
                    QFileDialog.getOpenFileName(dialog, "选择已有模型", "", "模型权重 (*.onnx *.ckpt *.th *.gguf);;所有文件 (*)")[0])
            if path:
                pending.append(path)
                dialog.accept()

        actions.addWidget(button("选择文件", lambda: choose(False)))
        actions.addWidget(button("选择目录", lambda: choose(True)))
        if self.model_paths:
            actions.addWidget(button("清除手动位置", lambda: (pending.append(False), dialog.accept())))
        actions.addStretch()
        actions.addWidget(button("关闭", dialog.reject))
        layout.addLayout(actions)
        dialog.exec()
        if not pending:
            return
        selected = pending[0]

        def continue_setup():
            required = {model.id for model in selected_models(model_ids)}
            if after and required <= self.models.keys():
                after()
            else:
                self.model_dialog(after, model_ids=model_ids)

        if isinstance(selected, tuple):
            def downloaded(result):
                self.models.update(result)
                self.status.setText("模型已安装")
                continue_setup()

            self.launch("download", downloaded, cache=str(cache_dir()), paths=self.model_paths, model_ids=selected)
        else:
            self.model_paths = list(dict.fromkeys([selected, *self.model_paths])) if selected else []
            self.settings.setValue("model_paths", self.model_paths)
            self.scan_models(continue_setup, model_ids=model_ids)

    def confirm_leave(self):
        if not self.dirty:
            return True
        clicked = QMessageBox.question(self, "保存项目", "当前项目有修改。是否先保存？",
                                       QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                       | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        if clicked == QMessageBox.StandardButton.Save:
            return self.save_project()
        return clicked == QMessageBox.StandardButton.Discard

    def choose_audio(self):
        if not self.busy():
            path, _ = QFileDialog.getOpenFileName(self, "导入音频", "", AUDIO_FILTER)
            if path:
                self.import_audio(Path(path))

    def import_audio(self, path: Path):
        if self.busy() or not self.confirm_leave():
            return

        def imported(result):
            source = path.resolve()
            workspace = None
            if result["converted"]:
                workspace = TemporaryDirectory(prefix=".bapu-source-")
                source = Path(workspace.name) / "original.wav"
                shutil.move(result["path"], source)
            self.set_project(Project(path.stem, source, result["duration"]), True)
            self.source_workspace = workspace
            self.status.setText("音轨已提取并导入" if workspace else "音频已导入")

        self.launch("import", imported, audio=str(path))

    def choose_project(self):
        if not self.busy():
            path, _ = QFileDialog.getOpenFileName(self, "打开扒谱项目", "", "扒谱项目 (*.bapu)")
            if path:
                self.open_project(Path(path))

    def open_project(self, path: Path):
        if self.busy() or not self.confirm_leave():
            return
        try:
            self.set_project(load(path), False)
            self.status.setText("项目已打开")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.show_error("无法打开项目", exc)

    def set_project(self, project, dirty):
        self.stop_audio()
        self.clear_track_workspace()
        self.clear_source_workspace()
        self.project, self.dirty = project, dirty
        self.choose_stems(set(self.stem_choices))
        self.bar = 0
        self.playback_source = self.track_label
        self.seek.setValue(0)
        self.refresh()
        self.board.reveal(0)

    def save_project(self, checked=False, *, save_as=False) -> bool:
        if not self.project:
            return False
        path = self.project.path
        if path is None or save_as:
            name, _ = QFileDialog.getSaveFileName(self, "保存扒谱项目", self.project.title + ".bapu", "扒谱项目 (*.bapu)")
            if not name:
                return False
            path = Path(name).with_suffix(".bapu")
        try:
            save(self.project, path)
            if self.track_workspace and self.stem_mixer is not None:
                self.stop_audio()
            self.clear_track_workspace()
            self.dirty = False
            self.status.setText(f"已保存 · {path.name}")
            self.refresh()
            return True
        except (OSError, ValueError) as exc:
            self.show_error("保存失败", exc)
            return False

    def clear_track_workspace(self):
        if self.track_workspace:
            self.track_workspace.cleanup()
            self.track_workspace = None

    def clear_source_workspace(self):
        if self.source_workspace:
            self.source_workspace.cleanup()
            self.source_workspace = None

    def start_separation(self):
        if self.project and not self.busy():
            self.scan_models(self.choose_separation, model_ids=SEPARATION_MODELS)

    def choose_separation(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("分轨")
        layout = QVBoxLayout(dialog)
        options = QComboBox()
        options.setAccessibleName("分轨方式")
        default = None
        for mode_id, mode in MODES.items():
            available = mode.model_id in self.models
            options.addItem(f"{mode.title} · {'本机可用' if available else '可下载安装'}", mode_id)
            if available and default is None:
                default = options.count() - 1
        if default is not None:
            options.setCurrentIndex(default)
        layout.addWidget(label("分轨方式", "section"))
        layout.addWidget(options)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok = controls.button(QDialogButtonBox.StandardButton.Ok)

        def update_action():
            available = MODES[options.currentData()].model_id in self.models
            ok.setText("开始分轨" if available else "安装或指定模型…")

        options.currentIndexChanged.connect(update_action)
        update_action()
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        layout.addWidget(controls)
        if dialog.exec():
            mode_id = options.currentData()
            model_id = MODES[mode_id].model_id
            if model_id in self.models:
                self.run_separation(mode_id)
            else:
                self.model_dialog(lambda: self.run_separation(mode_id), model_ids=(model_id,))

    def run_separation(self, mode_id):
        if self.project.tracks and any(track.score for track in self.project.tracks.values()):
            if QMessageBox.question(
                self, "重新分轨", "分轨成功后将替换现有分轨和对应的简谱。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return
        mode = MODES[mode_id]

        def separated(result):
            if tuple(result) != mode.tracks:
                raise ValueError("分轨结果与所选方式不符")
            workspace = TemporaryDirectory(prefix=".bapu-tracks-")
            target = Path(workspace.name) / "stems"
            shutil.move(Path(result[mode.tracks[0]]).parent, target)
            self.stop_audio()
            self.clear_track_workspace()
            self.track_workspace = workspace
            self.project.tracks = {name: Track(target / Path(result[name]).name) for name in mode.tracks}
            self.choose_stems(set(self.stem_choices))
            self.select_track_by_name(mode.tracks[0])
            self.dirty = True
            self.status.setText(f"已分离 {len(mode.tracks)} 条音轨。可混听或选择单轨生成简谱。")

        self.launch("separate", separated, audio=str(self.project.audio), mode=mode_id, weight=self.models[mode.model_id])

    def select_track(self, index):
        name = self.tracks.itemData(index)
        if self.project and name and name != self.project.active_track and not self.busy():
            self.select_track_by_name(name)

    def select_track_by_name(self, name):
        if self.stem_mixer is None:
            self.stop_audio()
        self.project.active_track = name
        self.bar = 0
        if self.stem_mixer is None:
            self.playback_source = self.track_label
            self.seek.setValue(0)
        self.notes.clearSelection()
        self.refresh()
        self.board.reveal(0)

    def start_analysis(self):
        if not self.project or self.busy():
            return
        if self.score and QMessageBox.question(
            self, "重新分析", "分析成功后将替换当前谱面。是否继续？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        def analyze_when_ready():
            if not set(ANALYSIS_MODELS) <= self.models.keys():
                self.model_dialog(analyze_when_ready, model_ids=ANALYSIS_MODELS)
                return

            def analyzed(result):
                if self.stem_mixer is None:
                    self.stop_audio()
                self.project.active_score = score_from_dict(result)
                self.bar = 0
                self.dirty = True
                self.status.setText(f"已生成 {len(self.score.notes)} 个主旋律音符，待校对。")
                self.refresh()
                self.board.reveal(0)

            rhythm = None if self.project.active_track == MIX else str(self.project.audio)
            lyrics = asdict(self.project.lyrics) if self.project.lyrics else None
            self.launch("analyze", analyzed, audio=str(self.project.active_audio), weights=self.models,
                        rhythm_audio=rhythm, lyrics=lyrics, duration=self.project.duration)

        self.scan_models(analyze_when_ready)

    def make_blank(self):
        if self.project and self.score is None and not self.busy():
            self.project.active_score = Score()
            self.dirty = True
            self.refresh()

    def import_lyrics(self):
        if not self.project or self.busy():
            return
        filename, _ = QFileDialog.getOpenFileName(self, "导入歌词时间轴", "", "歌词时间轴 (*.lrc *.srt *.vtt)")
        if not filename:
            return
        try:
            lyrics = read_lyrics(Path(filename), self.project.duration)
        except (OSError, ValueError) as exc:
            self.show_error("无法导入歌词时间轴", exc)
            return
        self.project.lyrics = lyrics
        self.dirty = True
        self.refresh()
        granularity = "含逐字时间" if lyrics.word_starts else "逐行时间"
        self.status.setText(f"已导入 {len(lyrics.lines)} 行歌词 · {granularity}")

    def remove_lyrics(self):
        if self.project and not self.busy() and self.project.lyrics:
            self.project.lyrics = None
            self.dirty = True
            self.refresh()
            self.status.setText("已移除歌词时间轴")

    def adjust_lyric_offset(self):
        if not self.project or not self.project.lyrics or self.busy():
            return
        lyrics = self.project.lyrics
        offset, accepted = QInputDialog.getDouble(
            self, "校准歌词时间", "整体偏移（秒）。正值让歌词晚出现，负值让歌词早出现。",
            lyrics.offset_s, -60, 60, 3,
        )
        if accepted and offset != lyrics.offset_s:
            self.project.lyrics = replace(lyrics, offset_s=offset)
            self.dirty = True
            self.refresh()
            self.status.setText(f"歌词时间偏移 {offset:+.3f} 秒")

    def import_harmony(self):
        if not self.project or self.busy():
            return
        filename, _ = QFileDialog.getOpenFileName(self, "导入和弦时间轴", "", "SheetSage2 和弦时间轴 (*.tsv)")
        if filename:
            try:
                self.attach_harmony(Path(filename))
            except (OSError, ValueError) as exc:
                self.show_error("无法导入和弦", exc)

    def attach_harmony(self, path):
        harmony = read_tsv(path, self.project.duration)
        self.project.harmony = harmony
        self.dirty = True
        self.refresh()
        if self.score:
            self.status.setText(f"已添加吉他和弦 · {key_name(harmony.key_at(0))}")
        else:
            self.status.setText("已添加和弦与调性，生成旋律后显示在简谱上方")

    def start_harmony(self):
        if not self.project or self.busy():
            return
        cache_bin = cache_dir().parent / "bin" / ("yue-transcribe.exe" if os.name == "nt" else "yue-transcribe")
        candidates = (self.settings.value("harmony_runner", ""), os.getenv("BAPU_SHEETSAGE_RUNNER"),
                      str(cache_bin), shutil.which("yue-transcribe"))
        runner = next((path for path in candidates if path and Path(path).is_file() and os.access(path, os.X_OK)), None)
        if not runner:
            runner, _ = QFileDialog.getOpenFileName(self, "选择支持和弦时间轴的 yue-transcribe 程序")
            if not runner:
                return
            self.settings.setValue("harmony_runner", runner)

        def run_when_ready():
            if not set(HARMONY_MODELS) <= self.models.keys():
                self.model_dialog(run_when_ready, model_ids=HARMONY_MODELS)
                return
            audio = self.project.audio
            try:
                self.temporary = TemporaryDirectory(prefix=".bapu-harmony-")
                target = Path(self.temporary.name)
                if audio.suffix.lower() == ".flac":
                    from bapu.audio import write_analysis_wav

                    converted = target / "harmony-input.wav"
                    write_analysis_wav(audio, converted)
                    audio = converted
            except (OSError, ValueError, RuntimeError) as exc:
                if self.temporary:
                    self.temporary.cleanup()
                    self.temporary = None
                self.show_error("无法启动和弦识别", exc)
                return
            self.begin_job(QProcess(self), "harmony", self.attach_harmony, runner, [
                "--model", self.models["sheetsage"], "--mert", self.models["mert"],
                "--audio", str(audio), "--out", str(target / "score.abc"),
                "--harmony-tsv", str(target / "harmony.tsv"),
            ])

        self.scan_models(run_when_ready, model_ids=HARMONY_MODELS)

    def playback_duration(self) -> float:
        if self.playback_source == "简谱" and self.score and self.score.notes:
            return self.score.playback_duration + RELEASE_SECONDS
        return self.project.duration if self.project else 0

    def update_timeline(self):
        if self.playback_source == "简谱" and not (self.score and self.score.notes):
            self.playback_source = self.track_label
            self.seek.setValue(0)
        self.seek.setRange(0, round(self.playback_duration() * 10))
        self.seek_changed(self.seek.value())

    def seek_changed(self, value, position=None):
        self.time.setText(f"{self.playback_source} {clock(value / 10)} / {clock(self.playback_duration())}")
        lyrics = self.project.lyrics if self.project else None
        self.lyric_line.setVisible(bool(lyrics))
        active = None
        if lyrics:
            seconds = value / 10 if position is None else position
            if self.playback_source == "简谱" and self.score:
                seconds = self.score.audio_time(round(seconds * self.score.bpm * TPQ / 60))
            before, word, after, active = lyrics.lyric_at(seconds)
            if word:
                content = (f'{escape(before)}<span style="background-color:#d8e5ff;color:#253e85;font-weight:700;">'
                           f'{escape(word)}</span>{escape(after)}')
            else:
                content = escape(before) or "歌词时间轴"
            if self.lyric_line.text() != content:
                self.lyric_line.setText(content)
        if self.score:
            self.board.set_active_word(active if self.follow_score.isChecked() else None)

    def seek_playback(self):
        if self.full_playback is None and self.stem_mixer is None:
            return
        if self.seek.value() >= self.seek.maximum():
            self.stop_audio()
            return
        if self.stem_mixer is not None and self.playback_source in VOCAL_SOURCES:
            self.play_vocal(self.playback_source, seeking=True)
        elif self.stem_mixer is not None:
            self.play_stems(seeking=True)
        elif self.playback_source == "简谱":
            self.play_melody()
        elif self.playback_source in ARRANGEMENT_SOURCES:
            self.play_guitar(melody=self.playback_source in (DUET_PLAYBACK, TAB_DUET_PLAYBACK),
                             tablature=self.playback_source in (TAB_PLAYBACK, TAB_DUET_PLAYBACK))
        else:
            self.play_recording()

    def seek_action(self, action):
        if not self.seek.isSliderDown() and action != QAbstractSlider.SliderAction.SliderMove.value:
            QTimer.singleShot(0, self.seek_playback)

    def full_start(self, source: str, *, keep_position=False) -> float:
        position = self.seek.value() / 10
        if keep_position and self.playback_source == "简谱" and self.score:
            position = self.score.audio_time(round(position * self.score.bpm * TPQ / 60))
        self.stop_audio()
        if self.playback_source != source:
            self.playback_source = source
            self.update_timeline()
            self.seek.setValue(round(position * 10) if keep_position else 0)
        if self.seek.value() >= self.seek.maximum():
            self.seek.setValue(0)
        return self.seek.value() / 10

    def play_recording(self, checked=False, *, bar_only=False):
        if not self.project:
            return
        from bapu.audio import read_segment

        try:
            if bar_only and self.score:
                start = self.score.audio_time(self.bar * self.score.bar_ticks)
                end = self.score.audio_time((self.bar + 1) * self.score.bar_ticks)
                self.play(read_segment(self.project.active_audio, start, end), f"正在试听第 {self.bar + 1} 小节{self.track_label}")
            else:
                start = self.full_start(self.track_label)
                self.play(read_segment(self.project.active_audio, start, None), f"正在播放全曲{self.track_label}", start=start)
        except (OSError, ValueError, RuntimeError) as exc:
            self.show_error("试听失败", exc)

    def refresh_stems(self):
        names = tuple(self.project.tracks)
        self.stem_controls.setVisible(bool(names))
        self.stem_solo.setEnabled(self.project.active_track in self.project.tracks)
        if names == tuple(self.stem_choices):
            return
        for checkbox in self.stem_choices.values():
            self.stem_layout.removeWidget(checkbox)
            checkbox.deleteLater()
        self.stem_choices.clear()
        for index, name in enumerate(names):
            checkbox = QCheckBox(TRACK_LABELS[name])
            checkbox.setChecked(True)
            checkbox.toggled.connect(self.update_stems)
            self.stem_layout.insertWidget(index, checkbox)
            self.stem_choices[name] = checkbox
        self.update_stems()

    def selected_stems(self):
        return {name for name, checkbox in self.stem_choices.items() if checkbox.isChecked()}

    def choose_stems(self, selected):
        for name, checkbox in self.stem_choices.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(name in selected)
            checkbox.blockSignals(False)
        self.update_stems()

    def update_stems(self):
        selected = self.selected_stems()
        self.stem_play.setEnabled(bool(selected))
        if self.stem_mixer is not None and self.playback_source == STEM_PLAYBACK:
            self.stem_mixer.select(selected)
            if not self.busy():
                self.status.setText(f"正在播放 {len(selected)} 条音轨" if selected else "音轨已静音，播放进度继续")

    def play_stems(self, checked=False, *, seeking=False):
        if (not self.project or not self.project.tracks
                or (self.stem_mixer is not None and self.playback_source == STEM_PLAYBACK and not seeking)):
            return
        if self.playback_source != STEM_PLAYBACK and self.full_playback is not None:
            started, first, last = self.full_playback
            self.seek.setValue(round(min(last, first + monotonic() - started) * 10))
        self.stop_audio()
        if self.playback_source == "简谱" or self.seek.value() >= self.seek.maximum():
            self.seek.setValue(0)
        self.playback_source = STEM_PLAYBACK
        self.update_timeline()
        paths = {name: track.audio for name, track in self.project.tracks.items()}
        self.begin_stem_playback(paths, self.selected_stems())

    def play_vocal(self, source, *, seeking=False):
        if not self.project or "vocals" not in self.project.tracks:
            return
        from bapu.audio import score_accompaniment

        guitar, melody = VOCAL_SOURCES[source]
        score = self.vocal_score
        vocal = self.project.tracks["vocals"]
        position = self.seek.value() / 10
        if not seeking and self.stem_mixer is not None:
            position = self.stem_mixer.audible_position
        elif self.playback_source == "简谱" and self.score:
            position = self.score.audio_time(round(position * self.score.bpm * TPQ / 60))
        try:
            if (guitar and (not score or not self.project.harmony)) or (melody and (not score or not score.notes)):
                raise ValueError("请先生成对应的简谱或吉他和弦")
            accompaniment = (score_accompaniment(score, self.project.harmony, self.project.duration, guitar=guitar,
                                                  melody=melody, program=self.instrument.currentData())
                             if guitar or melody else None)
            self.stop_audio()
            if vocal.score and self.project.active_track != "vocals":
                self.select_track_by_name("vocals")
            if guitar == "tab":
                self.show_tab.setChecked(True)
            self.playback_source = source
            self.settings.setValue("vocal_mode", source)
            self.refresh_vocal_modes()
            self.update_timeline()
            self.seek.setValue(round(10 * position) if position < self.project.duration - 0.05 else 0)
            self.begin_stem_playback({"vocals": vocal.audio}, {"vocals"}, accompaniment=accompaniment)
        except (OSError, ValueError, RuntimeError) as exc:
            self.show_error("人声同步试听失败", exc)

    def begin_stem_playback(self, paths, selected, *, accompaniment=None):
        from bapu.mixer import StemMixer

        self.stem_mixer = StemMixer(paths, selected, self.seek.value() / 10, accompaniment=accompaniment,
                                    accompaniment_gain=self.accompaniment_volume.value() / 100)
        self.playing = True
        self.stop_button.setEnabled(True)
        self.status.setText("正在缓冲同步音轨…")

    def refresh_vocal_modes(self):
        has_vocals = "vocals" in self.project.tracks
        self.vocal_play.setVisible(has_vocals)
        self.accompaniment_controls.setVisible(has_vocals)
        score = self.vocal_score
        for source, (guitar, melody) in VOCAL_SOURCES.items():
            self.vocal_actions[source].setEnabled(bool((not guitar or (score and self.project.harmony))
                                                       and (not melody or (score and score.notes))))
        preferred = self.settings.value("vocal_mode", next(iter(VOCAL_SOURCES)), type=str)
        if preferred not in self.vocal_actions or not self.vocal_actions[preferred].isEnabled():
            preferred = next(source for source, action in self.vocal_actions.items() if action.isEnabled())
        self.vocal_play.setText(preferred)
        self.vocal_actions[preferred].setChecked(True)
        self.accompaniment_volume.setEnabled(any(VOCAL_SOURCES[preferred]))

    def change_accompaniment_volume(self, value):
        self.settings.setValue("accompaniment_volume", value)
        if self.stem_mixer is not None and self.playback_source in VOCAL_SOURCES:
            self.stem_mixer.set_accompaniment_gain(value / 100)

    def poll_stems(self):
        mixer = self.stem_mixer
        try:
            if mixer.error is not None:
                raise mixer.error
            if mixer.stream is None and mixer.ready.is_set() and mixer.frame < mixer.end:
                mixer.open_output()
                if self.playback_source in VOCAL_SOURCES:
                    self.status.setText(f"正在同步播放 {self.playback_source}")
                else:
                    self.update_stems()
            if not self.seek.isSliderDown():
                position = mixer.position if mixer.finished.is_set() else mixer.audible_position
                with QSignalBlocker(self.seek):
                    self.seek.setValue(round(position * 10))
                self.seek_changed(self.seek.value(), position=position)
                self.follow_at(position)
            if mixer.finished.is_set() or (mixer.ready.is_set() and mixer.stream is None and mixer.frame >= mixer.end):
                self.stop_audio()
                if not self.busy():
                    self.status.setText("播放结束")
        except (OSError, RuntimeError, ValueError) as exc:
            self.stop_audio()
            self.show_error("分轨播放失败", exc)

    def play_melody(self, checked=False, *, bar_only=False):
        from bapu.audio import render_melody

        if not self.score or not self.score.notes:
            return
        try:
            program = self.instrument.currentData()
            name = INSTRUMENTS[program]
            if bar_only:
                self.play(render_melody(self.score, self.bar, program=program),
                          f"正在试听第 {self.bar + 1} 小节 · {name}")
            else:
                start = self.full_start("简谱")
                self.play(render_melody(self.score, start_s=start, program=program),
                          f"正在播放全曲简谱 · {name}", start=start)
        except (OSError, ValueError, RuntimeError) as exc:
            self.show_error("试听失败", exc)

    def play_guitar(self, checked=False, *, melody=False, tablature=False):
        if not self.score or not self.project.harmony or (melody and not self.score.notes):
            return
        from bapu.audio import render_arrangement

        try:
            if tablature:
                self.show_tab.setChecked(True)
                source = TAB_DUET_PLAYBACK if melody else TAB_PLAYBACK
            else:
                source = DUET_PLAYBACK if melody else GUITAR_PLAYBACK
            start = self.full_start(source, keep_position=True)
            samples = render_arrangement(self.score, self.project.harmony, self.project.duration,
                                         start_s=start, program=self.instrument.currentData(), melody=melody,
                                         tablature=tablature)
            tone = "钢弦吉他分解和弦" if tablature else "钢弦吉他"
            self.play(samples, f"正在播放{source} · {tone}", start=start)
            self.follow_at(start)
        except (OSError, ValueError, RuntimeError) as exc:
            self.show_error("试听失败", exc)

    def change_instrument(self, _index):
        self.settings.setValue("instrument", self.instrument.currentData())
        if self.full_playback is not None and self.playback_source == "简谱":
            self.play_melody()
        elif self.full_playback is not None and self.playback_source in (DUET_PLAYBACK, TAB_DUET_PLAYBACK):
            self.play_guitar(melody=True, tablature=self.playback_source == TAB_DUET_PLAYBACK)
        elif self.stem_mixer is not None and VOCAL_SOURCES.get(self.playback_source, (None, False))[1]:
            self.play_vocal(self.playback_source)

    def play(self, pcm, message, *, start=None):
        import sounddevice as sd

        samples, rate = pcm
        if samples.size == 0:
            raise ValueError("这段音频没有可播放的采样")
        self.stop_audio()
        try:
            sd.play(samples, rate)
        except sd.PortAudioError as exc:
            raise RuntimeError(str(exc)) from exc
        self.playing = True
        self.full_playback = (monotonic(), start, start + len(samples) / rate) if start is not None else None
        self.stop_button.setEnabled(True)
        self.status.setText(message)

    def stop_audio(self):
        if self.playing:
            if self.stem_mixer is not None:
                self.stem_mixer.close()
                self.stem_mixer = None
            else:
                import sounddevice as sd

                sd.stop()
            self.playing = False
            self.full_playback = None
            self.follow_at(None)
            self.stop_button.setEnabled(False)
            self.status.setText("已停止试听")

    def set_verified(self, verified):
        if self.score:
            self.score.verified = verified
            self.dirty = True
            self.refresh()

    def commit_edit(self, updated):
        try:
            updated.validate()
        except ValueError as exc:
            self.show_error("无法应用修改", exc)
            return False
        if self.stem_mixer is None:
            self.stop_audio()
        self.project.active_score = replace(updated, verified=False)
        self.dirty = True
        self.refresh()
        return True

    def edit_grid(self):
        score = self.score
        if not score:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("速度和小节设置")
        form = QFormLayout(dialog)
        tempo = decimal_spin(20, 400, score.bpm, 1)
        numerator = QSpinBox()
        numerator.setRange(2, 12)
        numerator.setValue(score.numerator)
        denominator = QComboBox()
        denominator.addItems(["4", "8"])
        denominator.setCurrentText(str(score.denominator))
        offset = decimal_spin(-60, 60, score.offset_s, 0.05, 3)
        offset.setSuffix(" 秒")
        key = QComboBox()
        key.addItems(KEY_NAMES)
        key.setCurrentIndex(score.key_pc)
        key.setEnabled(self.project.harmony is None)
        form.addRow("速度（四分音符 / 分）", tempo)
        form.addRow("每小节拍数", numerator)
        form.addRow("每拍音符", denominator)
        form.addRow("第一小节原音起点", offset)
        form.addRow("简谱主音", key)
        form.addRow(label("手动修改节拍或起点后使用固定节拍。已写入的音符保留谱面拍位。", "quiet", True))
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        form.addRow(controls)
        if dialog.exec():
            rhythm = (tempo.value(), numerator.value(), int(denominator.currentText()), offset.value())
            updated = replace(score, key_pc=key.currentIndex())
            if rhythm != (score.bpm, score.numerator, score.denominator, round(score.offset_s, 3)):
                updated = replace(updated, bpm=rhythm[0], numerator=rhythm[1], denominator=rhythm[2],
                                  offset_s=rhythm[3], anchors=[], timing_label="手动节拍")
            if updated != score:
                self.commit_edit(updated)
                self.board.reveal(self.bar)

    def edit_note(self, checked=False, *, add=False):
        score = self.score
        if not score:
            return
        selected = self.notes.selectedItems()
        if not add and not selected:
            return
        existing = None if add else self.visible_notes[selected[0].row()]
        dialog = QDialog(self)
        dialog.setWindowTitle("添加音符" if add else "编辑音符")
        form = QFormLayout(dialog)
        pitch = QComboBox()
        pitch.addItems([f"{PITCH_NAMES[note % 12]}{note // 12 - 1}  ·  MIDI {note}" for note in range(128)])
        pitch.setCurrentIndex(existing.pitch if existing else 60)
        bar_start = self.bar * score.bar_ticks
        unit = GRID / score.beat_ticks
        origin = (existing.start - bar_start) / score.beat_ticks + 1 if existing else 1
        start = decimal_spin(min(1, origin), score.numerator + 1 - unit, origin, unit)
        length = decimal_spin(unit, max(96, existing.length / score.beat_ticks if existing else 1),
                              existing.length / score.beat_ticks if existing else 1, unit)
        form.addRow("音高", pitch)
        form.addRow("小节内起拍", start)
        form.addRow("时值（拍）", length)
        form.addRow(label(f"按 {unit:g} 拍对齐。延续音符的起拍以当前小节为参照。", "quiet", True))
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        controls.accepted.connect(dialog.accept)
        controls.rejected.connect(dialog.reject)
        form.addRow(controls)
        while dialog.exec():
            first = bar_start + round((start.value() - 1) / unit) * GRID
            duration = max(GRID, round(length.value() / unit) * GRID)
            note = replace(existing or Note(60, 0, GRID), pitch=pitch.currentIndex(), start=first, length=duration, edited=True)
            notes = [item for item in score.notes if item is not existing]
            if self.commit_edit(replace(score, notes=sorted([*notes, note], key=lambda item: item.start))):
                return

    def delete_note(self):
        rows = self.notes.selectedItems()
        if self.score and rows:
            note = self.visible_notes[rows[0].row()]
            self.commit_edit(replace(self.score, notes=[item for item in self.score.notes if item is not note]))

    def export(self, extension, *, tablature=False):
        if not self.score or (not tablature and not self.score.notes) or (tablature and not self.project.harmony):
            return
        formats = {"mid": "MIDI (*.mid)", "pdf": "简谱 PDF (*.pdf)"}
        title = self.project.title
        if self.project.active_track != MIX:
            title += f" · {self.track_label}"
        if tablature:
            title += " · 吉他分解六线谱"
        name, _ = QFileDialog.getSaveFileName(self, "导出乐谱", f"{title}.{extension}", formats[extension])
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != "." + extension:
            path = Path(name + "." + extension)
        try:
            if extension == "mid":
                atomic_write(path, lambda file: write_midi(self.score, file, program=self.instrument.currentData()))
            else:
                tabs = tablature_bars(self.score, self.project.harmony, self.project.duration) if tablature else None
                write_pdf(self.score, title, self.score.bar_count(self.project.duration), path,
                          harmony=self.project.harmony, tabs=tabs, lyrics=self.score_lyrics)
            self.status.setText(f"已导出 · {path.name}")
        except (OSError, ValueError) as exc:
            self.show_error("导出失败", exc)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if (len(urls) == 1 and urls[0].isLocalFile()
                and Path(urls[0].toLocalFile()).suffix.lower() in (*AUDIO_SUFFIXES, ".bapu")):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = Path(event.mimeData().urls()[0].toLocalFile())
        self.open_path(path)
        event.acceptProposedAction()

    def open_path(self, path):
        if self.busy():
            QTimer.singleShot(250, lambda: self.open_path(path))
        elif path.suffix.lower() == ".bapu":
            self.open_project(path)
        elif path.suffix.lower() in AUDIO_SUFFIXES:
            self.import_audio(path)

    def closeEvent(self, event):
        if self.confirm_leave():
            self.stop_audio()
            if self.process:
                self.cancel_job()
                if self.process:
                    self.process.waitForFinished(3000)
            self.clear_track_workspace()
            self.clear_source_workspace()
            event.accept()
        else:
            event.ignore()


class Application(QApplication):
    def __init__(self, argv):
        super().__init__(argv)
        self.window = None
        self.pending_files = []

    def event(self, event):
        if event.type() == QEvent.Type.FileOpen:
            path = Path(event.file())
            if self.window is not None:
                QTimer.singleShot(0, lambda: self.window.open_path(path))
            else:
                self.pending_files.append(path)
            return True
        return super().event(event)


def main():
    app = Application(sys.argv)
    app.setApplicationName("扒谱 Bapu")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.window = Window()
    app.window.show()
    for path in [*app.pending_files, *map(Path, sys.argv[1:])]:
        QTimer.singleShot(0, lambda path=path: app.window.open_path(path))
    return app.exec()
