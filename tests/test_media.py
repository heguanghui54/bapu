from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

from bapu.audio import AudioError, RELEASE_SECONDS, decode, probe, read_segment, render_melody
from bapu.notation import symbols, write_pdf
from bapu.score import Note, Score, TPQ


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_real_mp3_decoder_silence_and_damage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "tone.mp3"
            rate = 44100
            samples = (0.4 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.float32)
            sf.write(source, samples, rate, format="MP3")
            self.assertAlmostEqual(probe(source), 1, delta=0.1)
            original, decoded_rate = read_segment(source, 0.2, 0.5)
            self.assertEqual(decoded_rate, rate)
            self.assertEqual(len(original), 13230)
            sf.write(source, np.zeros(rate), rate, format="MP3")
            with self.assertRaisesRegex(AudioError, "静音"):
                decode(source)
            source.write_bytes(b"invalid mp3")
            with self.assertRaisesRegex(AudioError, "解码"):
                probe(source)

    def test_tied_score_and_pdf(self):
        score = Score(notes=[Note(72, TPQ * 3, TPQ * 2), Note(67, TPQ * 5, TPQ // 2)])
        self.assertTrue(symbols(score, 0)[-1].tie_out)
        self.assertTrue(symbols(score, 1)[0].tie_in)
        preview, rate = render_melody(score, 1)
        self.assertEqual(len(preview), 2 * rate)
        self.assertTrue(np.any(preview))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "校对.pdf"
            write_pdf(score, "两小节试听", 2, path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
            self.assertGreater(path.stat().st_size, 2000)

    def test_full_score_renders_across_bars_and_seeks(self):
        score = Score(notes=[Note(60, 0, TPQ), Note(67, 8 * TPQ, TPQ)])
        full, rate = render_melody(score)
        first_bar, _ = render_melody(score, 0)
        tail, _ = render_melody(score, start_s=4)
        self.assertEqual(len(full), round((score.playback_duration + RELEASE_SECONDS) * rate))
        self.assertEqual(len(first_bar), 2 * rate)
        self.assertEqual(len(tail), round((0.5 + RELEASE_SECONDS) * rate))
        np.testing.assert_array_equal(first_bar, full[:2 * rate])
        np.testing.assert_array_equal(tail, full[4 * rate:])
        self.assertTrue(np.any(tail))

    def test_acoustic_guitar_and_piano_have_distinct_sampled_playback(self):
        score = Score(notes=[Note(60, 0, TPQ)])
        piano, rate = render_melody(score, program=0)
        guitar, _ = render_melody(score, program=24)
        for audio in (piano, guitar):
            self.assertEqual(audio.shape[1], 2)
            self.assertTrue(np.isfinite(audio).all())
            self.assertGreater(float(np.max(np.abs(audio[:rate // 2]))), 0.01)
            self.assertTrue(np.any(audio[rate // 2:]))
        self.assertGreater(float(np.max(np.abs(piano - guitar))), 0.01)
