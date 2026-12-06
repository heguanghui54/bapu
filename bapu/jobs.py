"""File-based worker protocol, including GUI builds without a console."""

from dataclasses import asdict
import json
from pathlib import Path
import time

from bapu.project import atomic_write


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
        kind = request["kind"]
        if kind == "probe":
            from bapu.audio import probe

            report(0, "正在读取 MP3")
            result = probe(Path(request["audio"]))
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

            report(0, "正在验证分析模型")
            rhythm = request.get("rhythm_audio")
            result = asdict(analyze(Path(request["audio"]), request["weights"], report,
                                    rhythm_audio=Path(rhythm) if rhythm else None))
        else:
            raise ValueError(f"未知任务：{kind}")
        write_status({"progress": 100, "result": result})
    except Exception as exc:
        write_status({"error": str(exc) or type(exc).__name__})
        return 1
    return 0
