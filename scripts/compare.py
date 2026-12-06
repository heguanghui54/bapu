"""Compare the default transcription with an existing local SheetSage2 runner."""

from argparse import ArgumentParser
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from bapu.analysis import analyze, join_sustained_notes, resample_mono
from bapu.audio import decode, probe
from bapu.models import ANALYSIS_MODELS, cache_dir, find_models
from bapu.project import Project, Track, atomic_write, digest, save
from bapu.score import Candidate, infer_key, quantize, select_melody, write_midi


def save_vocal_comparison(output, audio, vocal, basic_score, events):
    from PySide6.QtWidgets import QApplication

    from bapu.notation import write_pdf

    with events.open(encoding="utf-8", newline="") as file:
        candidates = [
            Candidate(int(row["pitch"]), float(row["start_s"]), float(row["end_s"]), 1.0)
            for row in csv.DictReader(file, delimiter="\t") if row["track"] == "0"
        ]
    if not candidates:
        raise ValueError("SheetSage2 输出中没有人声旋律")
    notes = join_sustained_notes(quantize(basic_score, select_melody(candidates)), resample_mono(vocal))
    if not notes:
        raise ValueError("SheetSage2 没有可显示的人声音符")
    sheet_score = replace(basic_score, notes=[replace(note, confidence=None) for note in notes],
                          key_pc=infer_key(notes), engine="SheetSage2 + MERT-v2-FullSong")
    duration = probe(audio)
    qt = QApplication.instance() or QApplication([])
    for key, name, score in (("basic-pitch", "Basic Pitch", basic_score),
                             ("sheetsage2", "SheetSage2 + MERT-v2", sheet_score)):
        score.validate()
        title = f"{audio.stem} · {name}"
        project = Project(title, audio, duration, tracks={"vocals": Track(vocal, score)}, active_track="vocals")
        save(project, output / f"{key}.bapu")
        write_pdf(score, title, score.bar_count(duration), output / f"{key}.pdf")
        atomic_write(output / f"{key}.mid", lambda file: write_midi(score, file))
        print(f"{name}: {len(score.notes)} vocal notes")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="Local yue-transcribe executable")
    parser.add_argument("--sheetsage", type=Path, required=True, help="Existing SheetSage2-*.gguf")
    parser.add_argument("--models", type=Path, action="append", default=[], help="Default engine weights or directory")
    parser.add_argument("--vocal-track", type=Path,
                        help="One song's isolated vocal FLAC. Compare editable vocal scores on the original MP3's beat grid.")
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
    vocal = args.vocal_track.resolve(strict=True) if args.vocal_track else None
    if vocal and (len(sources) != 1 or vocal.suffix.lower() != ".flac"):
        parser.error("--vocal-track requires one original MP3 and one isolated FLAC")
    args.output.mkdir(parents=True, exist_ok=False)
    models = {"sheetsage2": {"file": sheet.name, "sha256": digest(sheet)},
              "mert": {"file": parent.name, "sha256": digest(parent)}}
    (args.output / "model-manifest.json").write_text(json.dumps(models, indent=2), encoding="utf-8")

    for index, audio in enumerate(sources, 1):
        output = args.output / f"{index:02d}-{audio.stem}"
        output.mkdir()
        print(f"Analyzing {audio.name}", flush=True)
        score = analyze(vocal or audio, paths, lambda *_: None, rhythm_audio=audio if vocal else None)
        (output / "basic-pitch-beat-this.json").write_text(
            json.dumps({"input_sha256": digest(audio), "score": asdict(score)}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        atomic_write(output / "basic-pitch-beat-this.mid", lambda file: write_midi(score, file))
        command = [str(runner), "--model", str(sheet), "--out", str((output / "sheetsage2.abc").resolve())]
        if vocal:
            import soundfile as sf

            data, rate = decode(vocal)
            if abs(len(data) / rate - probe(audio)) > 0.04:
                raise ValueError("人声轨与原始 MP3 的长度不匹配")
            events = (output / "sheetsage2-notes.tsv").resolve()
            with TemporaryDirectory(dir=output) as staging:
                wav = Path(staging).resolve() / "vocals.wav"
                sf.write(wav, data, rate, subtype="FLOAT")
                subprocess.run([*command, "--audio", str(wav), "--melody-only",
                                "--notes-tsv", str(events)], check=True)
            save_vocal_comparison(output, audio, vocal, score, events)
        else:
            subprocess.run([*command, "--audio", str(audio)], check=True)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
