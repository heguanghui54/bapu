"""Compare the default transcription with an existing local SheetSage2 runner."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import subprocess

from bapu.analysis import analyze
from bapu.models import ANALYSIS_MODELS, cache_dir, find_models
from bapu.project import atomic_write, digest
from bapu.score import write_midi


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="Local yue-transcribe executable")
    parser.add_argument("--sheetsage", type=Path, required=True, help="Existing SheetSage2-*.gguf")
    parser.add_argument("--models", type=Path, action="append", default=[], help="Default engine weights or directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for local comparison results")
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()

    sheet = args.sheetsage.resolve(strict=True)
    if not sheet.name.startswith("SheetSage2-") or sheet.suffix != ".gguf":
        parser.error("--sheetsage must be an existing SheetSage2-*.gguf file")
    parent = sheet.with_name("MERT-v2-FullSong-" + sheet.name.removeprefix("SheetSage2-"))
    if not parent.is_file():
        parser.error(f"Missing adjacent MERT checkpoint of the same quantization: {parent.name}")
    runner = args.runner.resolve(strict=True)
    paths = find_models([str(path) for path in args.models], cache_dir(), ANALYSIS_MODELS)
    if len(paths) != len(ANALYSIS_MODELS):
        parser.error("Prepare Basic Pitch and Beat This! weights before comparing.")
    sources = [path.resolve(strict=True) for path in args.audio]
    args.output.mkdir(parents=True, exist_ok=False)
    models = {"sheetsage2": {"file": sheet.name, "sha256": digest(sheet)},
              "mert": {"file": parent.name, "sha256": digest(parent)}}
    (args.output / "model-manifest.json").write_text(json.dumps(models, indent=2), encoding="utf-8")

    for index, audio in enumerate(sources, 1):
        output = args.output / f"{index:02d}-{audio.stem}"
        output.mkdir()
        print(f"Analyzing {audio.name}", flush=True)
        score = analyze(audio, paths, lambda *_: None)
        (output / "basic-pitch-beat-this.json").write_text(
            json.dumps({"input_sha256": digest(audio), "score": asdict(score)}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        atomic_write(output / "basic-pitch-beat-this.mid", lambda file: write_midi(score, file))
        subprocess.run([str(runner), "--model", str(sheet), "--audio", str(audio),
                        "--out", str((output / "sheetsage2.abc").resolve())], check=True)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
