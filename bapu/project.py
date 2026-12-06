"""Portable project metadata and an untouched, content-addressed MP3 copy."""

from dataclasses import asdict, dataclass
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from bapu.score import Note, Score

SCHEMA = 1


@dataclass
class Project:
    title: str
    audio: Path
    duration: float
    score: Score | None = None
    path: Path | None = None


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


def save(project: Project, path: Path) -> None:
    path = path.resolve()
    source_hash = digest(project.audio)
    assets = path.with_suffix(".assets")
    assets.mkdir(exist_ok=True)
    if assets.is_symlink() or not assets.is_dir():
        raise ValueError("项目音频目录无效")
    audio = assets / f"{source_hash}.mp3"
    if audio.is_symlink():
        raise ValueError("项目音频位置无效")
    if not audio.exists() or digest(audio) != source_hash:
        def copy_source(file):
            with project.audio.open("rb") as original:
                shutil.copyfileobj(original, file)
            with open(file.name, "rb") as copied:
                file.flush()
                if file_digest(copied, "sha256").hexdigest() != source_hash:
                    raise ValueError("原音在保存期间发生变化，请重新导入")
        atomic_write(audio, copy_source)
    if project.score:
        project.score.validate()
    data = {
        "schema": SCHEMA, "title": project.title, "duration": project.duration,
        "audio_sha256": source_hash, "score": asdict(project.score) if project.score else None,
    }
    atomic_write(path, lambda file: file.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()))
    project.path, project.audio = path, audio


def load(path: Path) -> Project:
    path = path.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema"] != SCHEMA:
        raise ValueError("该项目使用此版本无法读取的项目格式")
    source_hash = data["audio_sha256"]
    if not isinstance(source_hash, str) or len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash):
        raise ValueError("项目的音频校验值无效")
    assets = path.with_suffix(".assets")
    audio = assets / f"{source_hash}.mp3"
    if not audio.is_file() or assets.is_symlink() or audio.is_symlink():
        raise ValueError(f"找不到项目原音，请将 {assets.name} 文件夹和项目文件放在一起")
    if digest(audio) != source_hash:
        raise ValueError("项目原音的内容已变化，无法校验")
    duration = data["duration"]
    if not isfinite(duration) or duration <= 0:
        raise ValueError("项目音频时长无效")
    score = score_from_dict(data["score"]) if data["score"] is not None else None
    return Project(str(data["title"]), audio, duration, score, path)
