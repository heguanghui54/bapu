from dataclasses import asdict, replace
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf
import sounddevice as sd
from PySide6.QtWidgets import QApplication

from bapu.analysis import MODEL_RATE, join_candidate_sustains, join_sustained_notes
from bapu.audio import (
    AudioError, GUITAR_PROGRAM, RELEASE_SECONDS, add_sample, decode, guitar_strokes, prepare_import, probe, read_segment,
    render_arrangement, render_melody, score_accompaniment,
)
from bapu.harmony import Change, Harmony
from bapu.guitar import TUNING, tablature_bars
from bapu.lyrics import lyrics_from_dict, read_lyrics
from bapu.mixer import StemMixer
from bapu.notation import ScoreBoard, lyric_bars, measure_chords, symbols, write_pdf
from bapu.score import Candidate, Note, Score, TPQ, quantize, write_midi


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

    def test_import_flac_wave_and_an_mp4_with_a_video_track(self):
        import av

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rate = 44100
            samples = (0.3 * np.sin(2 * np.pi * 330 * np.arange(rate) / rate)).astype(np.float32)
            output = root / "decoded.wav"
            for extension, audio_format in (("flac", "FLAC"), ("wave", "WAV")):
                source = root / f"片段.{extension}"
                sf.write(source, samples, rate, format=audio_format)
                self.assertEqual(prepare_import(source, output), {"duration": 1.0, "converted": False})
                self.assertFalse(output.exists())
            source = root / "视频.mp4"
            with av.open(str(source), "w") as container:
                video = container.add_stream("mpeg4", rate=1)
                video.width = video.height = 32
                video.pix_fmt = "yuv420p"
                audio = container.add_stream("aac", rate=rate)
                audio.layout = "mono"
                picture = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
                tone = av.AudioFrame.from_ndarray(samples[None, :], format="fltp", layout="mono")
                tone.sample_rate = rate
                tone.pts = 0
                container.mux(video.encode(picture))
                container.mux(audio.encode(tone))
                container.mux(video.encode(None))
                container.mux(audio.encode(None))
            result = prepare_import(source, output)
            self.assertTrue(result["converted"])
            with av.open(str(source)) as container:
                decoded_frames = sum(frame.samples for frame in container.decode(audio=0))
            self.assertAlmostEqual(result["duration"], decoded_frames / rate)
            sound, decoded_rate = decode(output)
            self.assertEqual(decoded_rate, rate)
            self.assertGreater(np.max(np.abs(sound)), 0.1)

    def test_six_stems_switch_without_resetting_shared_audio_position(self):
        rate = 44100
        total = 6997
        first = 1000
        frames = StemMixer.OUTPUT_FRAMES
        names = ("vocals", "drums", "bass", "guitar", "piano", "other")
        time = np.arange(total) / rate
        stems = {name: 0.08 * np.sin(2 * np.pi * (101 + 89 * index) * time)
                 for index, name in enumerate(names)}
        with TemporaryDirectory() as tmp:
            paths = {name: Path(tmp) / f"{name}.flac" for name in names}
            for name, path in paths.items():
                sf.write(path, stems[name], rate, subtype="PCM_24")
            mixer = StemMixer(paths, set(names), first / rate)
            try:
                self.assertTrue(mixer.ready.wait(5))
                self.assertIsNone(mixer.error)
                self.assertEqual(mixer.frame, first)
                out = np.empty((frames, 2), dtype=np.float32)
                steps = [set(names), {"vocals"}, {"guitar", "piano"}, set(), set(names)]
                for position, selected in enumerate(steps):
                    mixer.select(selected)
                    start = first + position * frames
                    mixer.render(out, frames, None, None)
                    fade = len(mixer.fade)
                    expected = sum((stems[name][start + fade:start + frames] for name in selected),
                                   np.zeros(frames - fade))
                    np.testing.assert_allclose(out[fade:], np.column_stack((expected, expected)), atol=1e-6)
                    self.assertEqual(mixer.frame, start + frames)
                with self.assertRaises(sd.CallbackStop):
                    mixer.render(out, frames, None, None)
                self.assertEqual(mixer.frame, total)
                self.assertFalse(np.any(out[total - first - len(steps) * frames:]))
            finally:
                mixer.close()

    def test_vocal_and_score_mix_seek_to_the_same_frame_and_follow_the_output_clock(self):
        rate = 48000
        duration = 2.1
        score = Score(anchors=[0, 0.48, 1.01, 1.50, 2.10], notes=[Note(67, TPQ, 2 * TPQ)])
        harmony = Harmony([Change(0, "C"), Change(1.01, "D7")], [Change(0, "C")])
        render = score_accompaniment(score, harmony, duration, guitar="tab", melody=True, program=0)
        voice = (0.08 * np.sin(2 * np.pi * 173 * np.arange(round(duration * rate)) / rate)).astype(np.float32)
        first = round(0.714 * rate)
        rendered = render(0, len(voice), rate)
        self.assertTrue(np.any(rendered[first:first + StemMixer.OUTPUT_FRAMES]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocals.flac"
            sf.write(path, voice, rate, subtype="PCM_24")
            mixer = StemMixer({"vocals": path}, {"vocals"}, first / rate, accompaniment=render)
            try:
                self.assertTrue(mixer.ready.wait(5))
                self.assertIsNone(mixer.error)
                out = np.empty((mixer.OUTPUT_FRAMES, 2), dtype=np.float32)
                mixer.render(out, len(out), SimpleNamespace(outputBufferDacTime=100.2), None)
                np.testing.assert_allclose(out, voice[first:first + len(out), None] + rendered[first:first + len(out)],
                                           atol=1e-6)
                self.assertAlmostEqual(mixer.position, (first + len(out)) / rate)
                mixer.stream = SimpleNamespace(time=100.207)
                self.assertAlmostEqual(mixer.audible_position, first / rate + .007)
                mixer.stream.time = 100.1
                self.assertAlmostEqual(mixer.audible_position, first / rate)
                mixer.set_accompaniment_gain(1.5)
                length = len(out)
                mixer.render(out, length, None, None)
                start = first + length + len(mixer.fade)
                end = first + 2 * length
                np.testing.assert_allclose(out[len(mixer.fade):], voice[start:end, None] + 1.5 * rendered[start:end],
                                           atol=1e-6)
            finally:
                mixer.stream = None
                mixer.close()

    def test_timed_lyrics_highlight_repeated_words_and_follow_the_saved_offset(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "words.lrc"
            path.write_text("[00:00.50]<00:00.50>你<00:00.78>你<00:01.20>我\n", encoding="utf-8")
            lyrics = read_lyrics(path, 3)
            self.assertEqual(lyrics.lyric_at(.55), ("", "你", "你我", .50))
            self.assertEqual(lyrics.lyric_at(.86), ("你", "你", "我", .78))
            shifted = lyrics_from_dict(asdict(replace(lyrics, offset_s=.15)), 3)
            self.assertEqual(shifted.lyric_at(.60), ("", "", "", None))
            self.assertEqual(shifted.lyric_at(.94), ("你", "你", "我", .78))
            self.assertTrue(shifted.word_near(.93, .94))
            path.write_text("[00:00.50]你你我\n", encoding="utf-8")
            self.assertEqual(read_lyrics(path, 3).lyric_at(.94), ("你你我", "", "", None))

    def test_harmony_labels_and_playhead_share_the_recording_clock(self):
        score = Score(anchors=[0.0, 0.45, 0.94, 1.49, 2.04, 2.66],
                      notes=[Note(58, 0, TPQ)])
        harmony = Harmony([Change(0.45, "Bb"), Change(2.04, "F/A")], [Change(0, "Bb")])
        self.assertEqual(measure_chords(harmony, score, 0), [(TPQ, "Bb")])
        self.assertEqual(measure_chords(harmony, score, 1), [(4 * TPQ, "F/A")])
        board = ScoreBoard(lambda _: None)
        board.set_score(score, 4, 0, harmony)
        board.set_playhead(2.04)
        self.assertEqual(board.play_tick, 4 * TPQ)
        board.set_playhead(0.45)
        self.assertEqual(board.play_tick, TPQ)
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "和弦与旋律.pdf"
            write_pdf(score, "和弦与旋律", 4, output, harmony=harmony)
            self.assertTrue(output.read_bytes().startswith(b"%PDF-"))

    def test_guitar_and_melody_share_variable_beats_and_resume_on_the_same_clock(self):
        score = Score(anchors=[0.0, 0.43, 1.03, 1.45, 2.10],
                      notes=[Note(69, TPQ, TPQ * 2)])
        harmony = Harmony([Change(0.0, "C"), Change(1.03, "F/A"), Change(1.45, "N")], [Change(0.0, "C")])
        strokes = list(guitar_strokes(score, harmony, 2.10))
        self.assertEqual([round(stroke.onset, 2) for stroke in strokes], [0.0, 0.43, 0.73, 1.03])
        self.assertEqual(min(pitch for _, pitch in strokes[-1].strings), 45)
        self.assertFalse(strokes[1].upstroke)
        self.assertTrue(strokes[2].upstroke)
        self.assertEqual(strokes[2].strings, tuple(reversed(strokes[1].strings[-4:])))
        solo, rate = render_arrangement(score, harmony, 2.10)
        duet, _ = render_arrangement(score, harmony, 2.10, melody=True)
        suffix, _ = render_arrangement(score, harmony, 2.10, start_s=0.71, melody=True)
        np.testing.assert_array_equal(duet[round(0.71 * rate):], suffix)
        self.assertGreater(float(np.max(np.abs(solo[:round(rate * 0.2)]))), 0.01)
        self.assertTrue(np.any(duet[round(rate * 1.46):] != solo[round(rate * 1.46):]))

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

    def test_tablature_strings_frets_and_playback_use_the_same_events(self):
        score = Score(anchors=[0.0, 0.43, 1.03, 1.45, 2.10],
                      notes=[Note(69, TPQ, TPQ * 2)])
        harmony = Harmony([Change(0.0, "C"), Change(1.03, "F/A"), Change(1.45, "N")], [Change(0.0, "C")])
        plucks = tablature_bars(score, harmony, 2.10)[0]
        self.assertEqual([pluck.tick for pluck in plucks], list(range(0, 3 * TPQ, TPQ // 2)))
        self.assertEqual((plucks[0].string, plucks[0].fret), (1, 3))
        self.assertEqual((plucks[4].string, plucks[4].fret), (1, 0))
        with patch("bapu.audio.add_sample", wraps=add_sample) as samples:
            solo, rate = render_arrangement(score, harmony, 2.10, tablature=True)
        self.assertEqual([(call.args[3], call.args[4], call.args[6]) for call in samples.call_args_list],
                         [(TUNING[pluck.string] + pluck.fret,
                           round(score.audio_time(pluck.tick) * rate), GUITAR_PROGRAM) for pluck in plucks])
        self.assertTrue(np.any(solo[:rate // 5]))
        duet, _ = render_arrangement(score, harmony, 2.10, melody=True, tablature=True)
        tail, _ = render_arrangement(score, harmony, 2.10, start_s=0.71, melody=True, tablature=True)
        np.testing.assert_array_equal(duet[round(0.71 * rate):], tail)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "吉他六线谱.pdf"
            write_pdf(score, "吉他六线谱", score.bar_count(2.10), path,
                      harmony=harmony, tabs=tablature_bars(score, harmony, 2.10))
            self.assertTrue(path.read_bytes().startswith(b"%PDF-"))

    def test_arpeggio_exposes_third_and_seventh_and_allows_strings_to_ring(self):
        score = Score()
        harmony = Harmony([Change(0, "Gm7"), Change(2, "G7")], [Change(0, "Gm")])
        tabs = tablature_bars(score, harmony, 4)
        self.assertEqual([pluck.pitch % 12 for pluck in tabs[0][:3]], [7, 10, 5])
        self.assertEqual([pluck.pitch % 12 for pluck in tabs[1][:3]], [7, 11, 5])
        self.assertGreater(tabs[0][0].end, tabs[0][1].tick)
        self.assertTrue(all(pluck.end <= score.bar_ticks for pluck in tabs[0]))

    def test_lyrics_are_set_once_at_source_onsets_and_survive_old_projects(self):
        score = Score(notes=[Note(58, TPQ, 4 * TPQ, 0.52, 2.48), Note(62, 5 * TPQ, TPQ, 2.57, 2.92)])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.lrc"
            path.write_text("[00:00.52]<00:00.52>长<00:01.70>音<00:02.57>续\n", encoding="utf-8")
            lyrics = read_lyrics(path, 3)
        marks = lyric_bars(score, lyrics)
        self.assertEqual([(mark.tick, mark.text, mark.on_note) for mark in marks[0]][0], (TPQ, "长", True))
        self.assertEqual([(mark.text, mark.on_note) for mark in marks[0]], [("长", True), ("音", False)])
        self.assertEqual([(mark.tick, mark.text) for mark in marks[1]], [(5 * TPQ, "续")])
        self.assertTrue(symbols(score, 0)[-1].tie_out and symbols(score, 1)[0].tie_in)
        legacy = lyrics_from_dict({"lines": [dict(start_s=0.52, end_s=3, text="长音续")],
                                   "word_starts": [0.52, 1.70, 2.57]}, 3)
        self.assertEqual(legacy.words, lyrics.words)
        fixed = replace(lyrics, fixed_word_starts=[1.70])
        mark = lyric_bars(score, lyrics_from_dict(asdict(fixed), 3))[0][1]
        self.assertEqual((mark.tick, mark.text, mark.on_note, mark.continues_note),
                         (score.tick_at(1.70), "音", False, True))
        self.assertEqual(sum(note.start == mark.tick for note in score.notes), 0)

    def test_melody_sustain_strengthens_the_same_sample_and_respects_real_gaps(self):
        rate = 22050
        note = Note(58, 0, 4 * TPQ)
        score = Score(notes=[note])
        sustained, _ = render_melody(score, rate=rate)
        natural = np.zeros_like(sustained)
        add_sample(natural, 0, rate, 58, 0, 2 * rate, 0, 91,
                   np.linspace(1, 0, round(0.015 * rate))[:, None], tail=round(rate * RELEASE_SECONDS))
        np.testing.assert_array_equal(sustained[:rate // 8], natural[:rate // 8])
        late = slice(round(1.75 * rate), round(1.95 * rate))
        self.assertGreater(np.linalg.norm(sustained[late]), 1.6 * np.linalg.norm(natural[late]))
        score.notes = [Note(58, 0, TPQ, 0, 0.58), Note(60, TPQ + TPQ // 4, TPQ, 0.625, 1.0),
                       Note(62, 2 * TPQ + TPQ // 2, TPQ, 1.25, 1.75)]
        with patch("bapu.audio.add_sample", wraps=add_sample) as samples:
            render_melody(score, rate=rate)
        self.assertEqual(samples.call_count, 3)
        self.assertEqual(samples.call_args_list[0].args[5], round(0.625 * rate))
        self.assertEqual(samples.call_args_list[1].args[5], round(1.125 * rate))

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

    def test_held_note_uses_one_attack_but_rearticulated_pitch_stays_separate(self):
        time = np.arange(3 * MODEL_RATE) / MODEL_RATE
        audio = (0.25 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        first = Note(69, 3 * TPQ, TPQ, 0.5, 1.0, 0.9)
        second = Note(69, 4 * TPQ, 2 * TPQ, 1.0, 2.0, 0.8)
        score = Score(notes=join_sustained_notes([first, second], audio))
        self.assertEqual([(n.start, n.length) for n in score.notes], [(3 * TPQ, 3 * TPQ)])
        self.assertTrue(symbols(score, 0)[-1].tie_out and symbols(score, 1)[0].tie_in)
        render, _ = render_melody(score, program=24)
        expected, _ = render_melody(Score(notes=[Note(69, 3 * TPQ, 3 * TPQ)]), program=24)
        np.testing.assert_array_equal(render, expected)
        midi = BytesIO()
        write_midi(score, midi)
        events = mido.MidiFile(file=BytesIO(midi.getvalue())).tracks[0]
        self.assertEqual(sum(event.type == "note_on" for event in events), 1)
        self.assertEqual(next(event.time for event in events if event.type == "note_off"), 3 * TPQ)

        audio[round(0.97 * MODEL_RATE):round(1.015 * MODEL_RATE)] = 0
        self.assertEqual(join_sustained_notes([first, second], audio), [first, second])

    def test_transcription_checks_source_continuity_before_rhythm_quantization(self):
        time = np.arange(3 * MODEL_RATE) / MODEL_RATE
        audio = (0.24 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        left = Candidate(69, 0.51, 0.98, 0.9)
        right = Candidate(69, 1.07, 1.84, 0.8)
        candidates = [left, right]
        merged = join_candidate_sustains(candidates, audio)
        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].start_s, merged[0].end_s), (left.start_s, right.end_s))
        self.assertEqual(len(quantize(Score(), merged)), 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "lyrics.lrc"
            path.write_text("[00:00.50]<00:00.50>长<00:01.06>音\n", encoding="utf-8")
            lyrics = read_lyrics(path, 3)
            self.assertEqual(lyrics.word_starts, [0.5, 1.06])
            self.assertEqual(join_candidate_sustains(candidates, audio, lyrics), merged)
            softer = audio.copy()
            softer[round(0.995 * MODEL_RATE):round(1.035 * MODEL_RATE)] *= 0.35
            self.assertEqual(join_candidate_sustains(candidates, softer), merged)
            self.assertEqual(join_candidate_sustains(candidates, softer, lyrics), candidates)
            path.write_text("[00:00.50]长音", encoding="utf-8")
            self.assertEqual(join_candidate_sustains(candidates, audio, read_lyrics(path, 3)), merged)
        # A consonant can be loud enough to fill the gap in the volume envelope.
        first, last = round(0.985 * MODEL_RATE), round(1.055 * MODEL_RATE)
        audio[first:last] = np.random.default_rng(3).normal(0, 0.17, size=last - first)
        self.assertEqual(join_candidate_sustains(candidates, audio), candidates)
