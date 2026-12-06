"""Check that a packaged desktop worker can decode, separate and analyze a fixture."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from bapu.models import ANALYSIS_MODELS, cache_dir, prepare_models
from bapu.project import score_from_dict
from bapu.separation import DEMUCS_TRACKS, SAMPLE_RATE


def main():
    executable = Path(sys.argv[1]).resolve(strict=True)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        audio = root / "测试片段.mp3"
        rate = 22050
        segment = np.arange(rate // 2) / rate
        pulse = np.sin(2 * np.pi * segment * 440) * np.exp(-segment * 7)
        sf.write(audio, np.tile(pulse, 16), rate, format="MP3")

        def job(kind, **options):
            request = root / "request.json"
            request.write_text(json.dumps({"kind": kind, **options}, ensure_ascii=False), encoding="utf-8")
            status = root / "status.json"
            status.unlink(missing_ok=True)
            process = subprocess.run([str(executable), "--bapu-job", str(request)], timeout=240)
            assert status.is_file(), f"{kind} worker exited {process.returncode} before writing status"
            data = json.loads(status.read_text(encoding="utf-8"))
            assert process.returncode == 0 and "result" in data, data
            return data["result"]

        duration = job("probe", audio=str(audio))
        assert abs(duration - 8) < 0.1, duration

        cache = cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as staging:
            weights = prepare_models([], cache, Path(staging), lambda *_: None, (*ANALYSIS_MODELS, "demucs"))
        score = score_from_dict(job("analyze", audio=str(audio), weights=weights))
        assert score.notes and any(note.pitch == 69 for note in score.notes), score
        assert not score.verified
        stems = job("separate", audio=str(audio), mode="six", weight=weights["demucs"])
        assert tuple(stems) == DEMUCS_TRACKS, stems
        for path in stems.values():
            info = sf.info(path)
            assert info.format == "FLAC" and info.samplerate == SAMPLE_RATE
            assert info.channels == 2 and abs(info.duration - duration) < 0.01
        print(f"Packaged worker decoded {duration:.2f} s, produced {len(score.notes)} notes and separated {len(stems)} stems")


if __name__ == "__main__":
    main()
