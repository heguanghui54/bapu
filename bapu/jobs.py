"""File-based worker protocol, including GUI builds without a console."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from threading import Thread
import time

from bapu.project import atomic_write


def quit_after_owner_exits(owner_pid: int) -> None:
    while os.getppid() == owner_pid:
        time.sleep(0.5)
    os._exit(1)


def run_job(request_path: Path) -> int:
    def write_status(data):
        atomic_write(request_path.with_name("status.json"), lambda file: file.write(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        ))

    last = 0.0

    def report(percent: int, message: str) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last > 0.15 or percent == 0:
            write_status({"progress": percent, "message": message})
            last = now

    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        # A native desktop crash can leave inference running outside the window.
        if os.name == "posix" and (owner_pid := request.get("owner_pid")) is not None:
            Thread(target=quit_after_owner_exits, args=(owner_pid,), daemon=True).start()
        kind = request["kind"]
        if kind == "probe":
            from bapu.audio import probe

            report(0, "正在读取原始音频")
            result = probe(Path(request["audio"]))
        elif kind == "import":
            from bapu.audio import prepare_import

            report(0, "正在读取文件并提取音轨")
            output = request_path.parent / "original.wav"
            result = prepare_import(Path(request["audio"]), output)
            if result["converted"]:
                result["path"] = str(output)
        elif kind in ("models", "download"):
            from bapu.models import find_models, prepare_models

            report(0, "正在查找并校验本机模型")
            cache = Path(request["cache"])
            model_ids = request.get("model_ids")
            if kind == "models":
                result = find_models(request["paths"], cache, model_ids)
            else:
                result = prepare_models(request["paths"], cache, request_path.parent, report, model_ids)
        elif kind == "separate":
            from bapu.separation import separate

            report(0, "正在验证分轨模型")
            result = separate(Path(request["audio"]), request["mode"], Path(request["weight"]),
                              request_path.parent / "stems", report)
        elif kind == "analyze":
            from bapu.analysis import analyze
            from bapu.lyrics import lyrics_from_dict

            report(0, "正在验证分析模型")
            rhythm = request.get("rhythm_audio")
            lyrics = lyrics_from_dict(request["lyrics"], request["duration"]) if request.get("lyrics") else None
            result = asdict(analyze(Path(request["audio"]), request["weights"], report,
                                    rhythm_audio=Path(rhythm) if rhythm else None, lyrics=lyrics))
        else:
            raise ValueError(f"未知任务：{kind}")
        write_status({"progress": 100, "result": result})
    except Exception as exc:
        write_status({"error": str(exc) or type(exc).__name__})
        return 1
    return 0
