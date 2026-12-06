"""Find and verify local model weights before downloading anything."""

from dataclasses import dataclass
from importlib.resources import files
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from bapu.project import digest


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    purpose: str
    file: str
    aliases: list[str]
    size: int
    sha256: str
    url: str
    source: str
    license: str
    license_url: str


MODELS = tuple(Model(**entry) for entry in json.loads(files("bapu").joinpath("models.json").read_text(encoding="utf-8")))
ANALYSIS_MODELS = ("pitch", "beat")
SEPARATION_MODELS = ("demucs", "melband")
HARMONY_MODELS = ("sheetsage", "mert")


def selected_models(model_ids=None) -> tuple[Model, ...]:
    return MODELS if model_ids is None else tuple(model for model in MODELS if model.id in model_ids)


def cache_dir() -> Path:
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache"))
    return base / "Bapu" / "models"


def search_roots(custom: list[str], cache: Path) -> list[Path]:
    home = Path.home()
    xdg = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache"))
    torch_home = Path(os.environ.get("TORCH_HOME", xdg / "torch"))
    roots = [Path(value).expanduser() for value in custom]
    roots += [Path(value).expanduser() for value in os.environ.get("BAPU_MODEL_DIRS", "").split(os.pathsep) if value]
    roots += [cache, torch_home / "hub" / "checkpoints", home / "Library/Caches/torch/hub/checkpoints",
              home / "Downloads", home / "Downloads/models"]
    roots += [home / "Library/Application Support/Yuanye Music/models", home / ".config/Yuanye Music/models"]
    for variable in ("LOCALAPPDATA", "APPDATA", "XDG_DATA_HOME"):
        if value := os.environ.get(variable):
            roots.append(Path(value) / "Yuanye Music" / "models")
    if sys.platform == "darwin":
        for volume in sorted(Path("/Volumes").glob("*")):
            roots += [volume / "原野 Music 本机资料/Yuanye Music/models", volume / "Yuanye Music/models",
                      volume / "模型", volume / "models"]
    hf_default = Path(os.environ.get("HF_HOME", xdg / "huggingface")) / "hub"
    hf_hub = Path(os.environ.get("HF_HUB_CACHE", hf_default))
    roots += sorted((hf_hub / "models--KimberleyJSN--melbandroformer/snapshots").glob("*"))
    roots += sorted((hf_hub / "models--Serveurperso--YuE2-GGUF/snapshots").glob("*"))
    roots += [Path(location) for location in sys.path if location]
    roots += sorted((home / "Library" / "Python").glob("*/lib/python/site-packages"))
    if os.name == "nt" and (appdata := os.environ.get("APPDATA")):
        roots += sorted((Path(appdata) / "Python").glob("*/site-packages"))
    prefixes = {Path(sys.prefix), Path(sys.base_prefix), Path.home() / ".local", Path("/usr/local"), Path("/opt/homebrew")}
    prefixes.update(Path(value) for name in ("CONDA_PREFIX", "VIRTUAL_ENV") if (value := os.environ.get(name)))
    prefixes.update(Path(entry).parent for entry in os.get_exec_path() if entry)
    for prefix in sorted(prefixes):
        roots.extend(sorted(prefix.glob("lib/python*/site-packages")))
        roots.append(prefix / "Lib" / "site-packages")
    return list(dict.fromkeys(roots))


def valid(path: Path, model: Model) -> bool:
    try:
        return path.is_file() and path.stat().st_size == model.size and digest(path) == model.sha256
    except OSError:
        return False


def find_models(custom: list[str], cache: Path, model_ids=None) -> dict[str, str]:
    roots = search_roots(custom, cache)
    locations = ("", "models", "weights", "checkpoints", "hub/checkpoints", "icassp_2022",
                 "saved_models/icassp_2022", "basic_pitch/saved_models/icassp_2022",
                 "optional-modules/local-vocal-separator/downloads", "local-vocal-separator/downloads", "downloads",
                 "demucs", "Demucs_Models/v4_repo", "models/Demucs_Models/v4_repo", "models/MDX_Net_Models")
    ready = {}
    for model in selected_models(model_ids):
        for root in roots:
            candidates = [root / location / name for location in locations for name in (model.file, *model.aliases)]
            if root.is_file():
                candidates = [root]
            path = next((item for item in candidates if valid(item, model)), None)
            if path is not None:
                ready[model.id] = str(path.resolve())
                break
    return ready


def prepare_models(custom: list[str], cache: Path, staging: Path, report, model_ids=None) -> dict[str, str]:
    ready = find_models(custom, cache, model_ids)
    missing = [model for model in selected_models(model_ids) if model.id not in ready]
    total, downloaded = sum(model.size for model in missing), 0
    for model in missing:
        report(round(downloaded / total * 98), f"正在下载 {model.name}")
        cache.mkdir(parents=True, exist_ok=True)
        request = Request(model.url, headers={"User-Agent": "Bapu model setup", "Accept-Encoding": "identity"})
        temporary = None
        try:
            with NamedTemporaryFile(dir=staging, prefix=model.id, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                with urlopen(request, timeout=45) as response:
                    received = 0
                    while chunk := response.read(256 * 1024):
                        output.write(chunk)
                        received += len(chunk)
                        if received > model.size:
                            raise ValueError(f"{model.name} 大小与模型清单不一致")
                        report(round((downloaded + received) / total * 98), f"正在下载 {model.name}")
            if not valid(temporary, model):
                raise ValueError(f"{model.name} 文件校验失败")
            path = cache / model.file
            os.replace(temporary, path)
            ready[model.id] = str(path.resolve())
            downloaded += model.size
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
    return ready
