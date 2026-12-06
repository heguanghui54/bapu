"""Portable project metadata and content-addressed audio assets."""

from dataclasses import asdict, dataclass, field
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from bapu.harmony import Harmony, from_dict as harmony_from_dict
from bapu.lyrics import Lyrics, lyrics_from_dict
from bapu.score import Note, Score

MIX = "mix"
SOURCE_FORMATS = ("mp3", "flac", "wav")
TRACK_LABELS = {
    MIX: "原始音频", "vocals": "人声", "accompaniment": "伴奏",
    "drums": "鼓", "bass": "贝斯", "guitar": "吉他", "piano": "钢琴",
    "other": "其他伴奏", "background": "其余伴奏",
}


@dataclass
class Track:
    audio: Path
    score: Score | None = None


@dataclass
class Project:
    title: str
    audio: Path
    duration: float
    score: Score | None = None
    path: Path | None = None
    tracks: dict[str, Track] = field(default_factory=dict)
    active_track: str = MIX
    harmony: Harmony | None = None
    lyrics: Lyrics | None = None

    @property
    def active_audio(self) -> Path:
        return self.audio if self.active_track == MIX else self.tracks[self.active_track].audio

    @property
    def active_score(self) -> Score | None:
        return self.score if self.active_track == MIX else self.tracks[self.active_track].score

    @active_score.setter
    def active_score(self, score: Score | None) -> None:
        if self.active_track == MIX:
            self.score = score
        else:
            self.tracks[self.active_track].score = score


def atomic_write(path: Path, write) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".bapu-", delete=False) as target:
            temporary = Path(target.name)
            write(target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def score_from_dict(data: dict) -> Score:
    data = dict(data)
    data["notes"] = [Note(**item) for item in data["notes"]]
    score = Score(**data)
    score.validate()
    return score


def store_audio(source: Path, assets: Path, extension: str) -> tuple[str, Path]:
    source_hash = digest(source)
    audio = assets / f"{source_hash}.{extension}"
    if audio.is_symlink():
        raise ValueError("项目音频位置无效")
    if not audio.exists() or digest(audio) != source_hash:
        def copy_source(file):
            with source.open("rb") as original:
                shutil.copyfileobj(original, file)
            with open(file.name, "rb") as copied:
                file.flush()
                if file_digest(copied, "sha256").hexdigest() != source_hash:
                    raise ValueError("音频在保存期间发生变化，请重新打开项目")
        atomic_write(audio, copy_source)
    return source_hash, audio


def serialize_score(score: Score | None) -> dict | None:
    if score is None:
        return None
    score.validate()
    return asdict(score)


def save(project: Project, path: Path) -> None:
    path = path.resolve()
    assets = path.with_suffix(".assets")
    assets.mkdir(exist_ok=True)
    if assets.is_symlink() or not assets.is_dir():
        raise ValueError("项目音频目录无效")
    if MIX in project.tracks or not project.tracks.keys() <= TRACK_LABELS.keys():
        raise ValueError("项目含有无法识别的分轨")
    if project.active_track != MIX and project.active_track not in project.tracks:
        raise ValueError("当前音轨不在项目中")
    source_format = project.audio.suffix.lower().removeprefix(".")
    source_format = "wav" if source_format == "wave" else source_format
    if source_format not in SOURCE_FORMATS:
        raise ValueError("项目原音必须是 MP3、FLAC 或 WAV")
    source_hash, audio = store_audio(project.audio, assets, source_format)
    data = {
        "schema": 3 if project.harmony else 2 if project.tracks else 1, "title": project.title, "duration": project.duration,
        "audio_sha256": source_hash, "score": serialize_score(project.score),
    }
    if project.harmony:
        project.harmony.validate(project.duration)
        data["harmony"] = asdict(project.harmony)
    if source_format != "mp3" or project.lyrics:
        data.update(schema=4, audio_format=source_format)
    if project.lyrics:
        project.lyrics.validate(project.duration)
        data["lyrics"] = asdict(project.lyrics)
    saved_tracks = {}
    if project.tracks:
        data["active_track"] = project.active_track
        data["tracks"] = {}
        for name, track in project.tracks.items():
            track_hash, track_path = store_audio(track.audio, assets, "flac")
            data["tracks"][name] = {"audio_sha256": track_hash, "score": serialize_score(track.score)}
            saved_tracks[name] = Track(track_path, track.score)
    atomic_write(path, lambda file: file.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()))
    project.path, project.audio, project.tracks = path, audio, saved_tracks


def load_audio(assets: Path, source_hash: str, extension: str, name: str) -> Path:
    if not isinstance(source_hash, str) or len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash):
        raise ValueError("项目的音频校验值无效")
    audio = assets / f"{source_hash}.{extension}"
    if not audio.is_file() or assets.is_symlink() or audio.is_symlink():
        raise ValueError(f"找不到{name}，请将 {assets.name} 文件夹和项目文件放在一起")
    if digest(audio) != source_hash:
        raise ValueError(f"{name}的内容已变化，无法校验")
    return audio


def load(path: Path) -> Project:
    path = path.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema"] not in (1, 2, 3, 4):
        raise ValueError("该项目使用此版本无法读取的项目格式")
    assets = path.with_suffix(".assets")
    source_format = data["audio_format"] if data["schema"] == 4 else "mp3"
    if source_format not in SOURCE_FORMATS:
        raise ValueError("无法识别项目的原音格式")
    audio = load_audio(assets, data["audio_sha256"], source_format, "项目原音")
    duration = data["duration"]
    if not isfinite(duration) or duration <= 0:
        raise ValueError("项目音频时长无效")
    score = score_from_dict(data["score"]) if data["score"] is not None else None
    tracks = {}
    active_track = MIX
    if data["schema"] >= 2:
        for name, values in data.get("tracks", {}).items():
            if name == MIX or name not in TRACK_LABELS:
                raise ValueError("项目含有无法识别的分轨")
            track_audio = load_audio(assets, values["audio_sha256"], "flac", TRACK_LABELS[name])
            track_score = score_from_dict(values["score"]) if values["score"] is not None else None
            tracks[name] = Track(track_audio, track_score)
        active_track = data.get("active_track", MIX)
        if active_track != MIX and active_track not in tracks:
            raise ValueError("当前音轨不在项目中")
    harmony = harmony_from_dict(data["harmony"], duration) if "harmony" in data else None
    lyrics = lyrics_from_dict(data["lyrics"], duration) if "lyrics" in data else None
    return Project(str(data["title"]), audio, duration, score, path, tracks, active_track, harmony, lyrics)
