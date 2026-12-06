from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bapu import models
from bapu.guitar import TUNING, finger_groups, guitar_voicing
from bapu.harmony import read_tsv
from bapu.lyrics import read_lyrics
from bapu.project import MIX, Project, Track, load, save
from bapu.score import Candidate, GRID, Note, Score, TPQ, make_grid, quantize, select_melody, write_midi


class ScoreTests(unittest.TestCase):
    def test_guitar_diagrams_use_the_named_chord_and_slash_bass(self):
        cases = {
            "Bb": ({10, 2, 5}, 10),
            "F/A": ({5, 9, 0}, 9),
            "Bb/D": ({10, 2, 5}, 2),
            "Em7b5": ({4, 7, 10, 2}, 4),
            "Eb/F": ({3, 7, 10, 5}, 5),
            "D7/F#": ({2, 6, 9, 0}, 6),
        }
        for symbol, (tones, bass) in cases.items():
            with self.subTest(symbol=symbol):
                frets = guitar_voicing(symbol)
                self.assertIsNotNone(frets)
                pitches = [pitch + fret for pitch, fret in zip(TUNING, frets) if fret >= 0]
                self.assertEqual({pitch % 12 for pitch in pitches}, tones)
                self.assertEqual(min(pitches) % 12, bass)
                self.assertLessEqual(len(finger_groups(frets)), 4)
        self.assertIn((1, 1, 5), finger_groups(guitar_voicing("Bb")))
        self.assertIsNone(guitar_voicing("N.C."))

    def test_detected_grid_preserves_beat_timing(self):
        grid = make_grid([0.12, 0.64, 1.20, 1.75, 2.28, 2.80, 3.34], [0.12, 1.75, 3.34])
        self.assertEqual(grid.numerator, 3)
        self.assertAlmostEqual(grid.audio_time(4 * TPQ), 0.64)
        self.assertAlmostEqual(grid.tick_at(0.92), 4.5 * TPQ)
        grid.validate()

    def test_monophonic_quantization_and_midi(self):
        import mido

        candidates = [Candidate(42, 0, 0.9, 0.4), Candidate(65, 0, 0.42, 0.95),
                      Candidate(67, 0.43, 0.86, 0.95)]
        score = Score(bpm=110, numerator=6, denominator=8)
        score.notes = quantize(score, select_melody(candidates))
        self.assertEqual([note.pitch for note in score.notes], [65, 67])
        score.notes[0] = replace(score.notes[0], pitch=66, edited=True)
        target = BytesIO()
        write_midi(score, target)
        messages = mido.MidiFile(file=BytesIO(target.getvalue())).tracks[0]
        self.assertEqual((messages[0].numerator, messages[0].denominator), (6, 8))
        self.assertEqual(messages[1].tempo, mido.bpm2tempo(110))
        self.assertEqual([message.note for message in messages if message.type == "note_on"], [66, 67])
        self.assertEqual(sum(message.time for message in messages), score.notes[-1].end)


class ProjectTests(unittest.TestCase):
    def test_save_a_wave_project_with_subtitle_lyrics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "音乐.wave"
            wav.write_bytes(b"original audio bytes")
            subtitle = root / "字幕.srt"
            subtitle.write_text("1\n00:00:00,500 --> 00:00:01,500\n第一句\n\n"
                                "2\n00:00:01,700 --> 00:00:03,200\n第二句\n", encoding="utf-16")
            lyrics = read_lyrics(subtitle, 3)
            self.assertEqual(lyrics.text_at(1), "第一句")
            self.assertEqual(lyrics.text_at(1.6), "")
            self.assertEqual(lyrics.text_at(2), "第二句")
            project = Project("歌词试听", wav, 3, lyrics=lyrics)
            target = root / "song.bapu"
            save(project, target)
            reopened = load(target)
            self.assertEqual(reopened, project)
            self.assertEqual(reopened.audio.suffix, ".wav")
            self.assertEqual(reopened.audio.read_bytes(), wav.read_bytes())

    def test_harmony_time_axis_survives_melody_edits_and_reopening(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "原音.mp3"
            original.write_bytes(b"original")
            tsv = root / "harmony.tsv"
            tsv.write_text("kind\ttime_s\tvalue\nkey\t0.01\tBb\nchord\t0.75\tA#/C##\nchord\t1.4\tN\n",
                           encoding="utf-8")
            harmony = read_tsv(tsv, 2)
            score = Score(notes=[Note(58, 0, GRID)])
            project = Project("和弦试听", original, 2, score=score, harmony=harmony)
            path = root / "score.bapu"
            save(project, path)
            reopened = load(path)
            self.assertEqual(reopened.harmony, harmony)
            self.assertEqual(reopened.harmony.tonic_at(0), 10)
            self.assertEqual(reopened.harmony.chords[0].value, "Bb/D")
            self.assertEqual(reopened.harmony.chords[0].time_s, 0.75)
            reopened.score = replace(score, bpm=92)
            save(reopened, path)
            self.assertEqual(load(path).harmony, harmony)

    def test_reopen_edit_save_as_and_verify_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "输入.mp3"
            original.write_bytes(b"original input bytes")
            project = Project("输入", original, 2.0, Score(notes=[Note(60, 0, GRID, edited=True)]))
            first = root / "first.bapu"
            save(project, first)
            reopened = load(first)
            self.assertEqual(project, reopened)
            reopened.score.notes[0] = replace(reopened.score.notes[0], pitch=72)
            second = root / "second.bapu"
            save(reopened, second)
            self.assertEqual(load(second).score.notes[0].pitch, 72)
            self.assertEqual(load(first).score.notes[0].pitch, 60)
            self.assertEqual(original.read_bytes(), b"original input bytes")
            self.assertEqual(reopened.audio.read_bytes(), original.read_bytes())
            reopened.audio.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "校验"):
                load(second)

    def test_reopen_selected_stem_and_keep_separate_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "输入.mp3"
            vocals = root / "人声.flac"
            original.write_bytes(b"original")
            vocals.write_bytes(b"vocals")
            project = Project("输入", original, 2.0, Score(notes=[Note(60, 0, GRID)]),
                              tracks={"vocals": Track(vocals)}, active_track="vocals")
            project.active_score = Score(notes=[Note(64, 0, GRID)])
            path = root / "tracks.bapu"
            save(project, path)
            reopened = load(path)
            self.assertEqual(reopened, project)
            self.assertEqual(reopened.active_audio.suffix, ".flac")
            self.assertEqual(reopened.active_score.notes[0].pitch, 64)
            reopened.active_track = MIX
            self.assertEqual(reopened.active_score.notes[0].pitch, 60)
            reopened.tracks["vocals"].audio.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "人声.*校验"):
                load(path)


class ModelTests(unittest.TestCase):
    def test_install_only_requested_separation_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = replace(models.MODELS[2], size=7, sha256=sha256(b"weights").hexdigest())
            all_models = (*models.MODELS[:2], model, models.MODELS[3])
            with patch.object(models, "MODELS", all_models):
                with patch.object(models, "urlopen", return_value=BytesIO(b"weights")) as fetch:
                    ready = models.prepare_models([], root / "cache", root, lambda *_: None, ("demucs",))
            self.assertEqual(list(ready), ["demucs"])
            fetch.assert_called_once()

    def test_reuse_shared_file_and_download_only_the_missing_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "renamed.onnx"
            shared.write_bytes(b"existing")
            pitch = replace(models.MODELS[0], size=8, sha256=sha256(b"existing").hexdigest())
            beat = replace(models.MODELS[1], size=7, sha256=sha256(b"missing").hexdigest())
            cache = root / "cache"
            with patch.object(models, "MODELS", (pitch, beat)), patch.object(models, "urlopen", return_value=BytesIO(b"missing")) as fetch:
                resolved = models.prepare_models([str(shared)], cache, root, lambda *_: None)
                self.assertEqual(resolved, {"pitch": str(shared.resolve()), "beat": str((cache / beat.file).resolve())})
                self.assertFalse((cache / pitch.file).exists())
                fetch.assert_called_once()
                fetch.reset_mock()
                self.assertEqual(models.prepare_models([str(shared)], cache, root, lambda *_: None), resolved)
                fetch.assert_not_called()

    def test_verify_automatic_torch_cache_alias_and_reject_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            alias = root / "hub" / "checkpoints" / "beat_this-final0.ckpt"
            alias.parent.mkdir(parents=True)
            alias.write_bytes(b"weights")
            model = replace(models.MODELS[1], size=7, sha256=sha256(b"weights").hexdigest())
            with patch.dict("os.environ", {"TORCH_HOME": tmp}), patch.object(models, "MODELS", (model,)):
                self.assertEqual(models.find_models([], root / "cache"), {"beat": str(alias.resolve())})
                alias.write_bytes(b"damaged")
                self.assertEqual(models.find_models([], root / "cache"), {})
