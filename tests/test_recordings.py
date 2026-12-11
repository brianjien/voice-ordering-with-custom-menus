import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from voice_ordering.data import read_jsonl
from voice_ordering.menu import Menu
from voice_ordering.speech import DEFAULT_WHISPER_MODEL, WhisperTranscriber, evaluate_audio, word_errors

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/raw/doordash/manifest.jsonl"
CACHE = ROOT / "artifacts/whisper"
MODEL = ROOT / "artifacts/crf/model.crfsuite"
READY = MANIFEST.exists() and MODEL.exists() and any(CACHE.glob(f"models--Systran--faster-whisper-{DEFAULT_WHISPER_MODEL}/snapshots/*/model.bin"))


class RecordingTests(unittest.TestCase):
    def test_word_errors_and_corpus_score(self):
        for reference, hypothesis, expected in [("One pizza!", "one pizza", (0, 2)), ("one large pizza", "one small pizza please", (2, 3)), ("", "pizza", (1, 0))]:
            with self.subTest(reference=reference):
                self.assertEqual(word_errors(reference, hypothesis), expected)
        transcriber = Mock()
        transcriber.transcribe.side_effect = [{"text": text, "duration_seconds": 2} for text in ("one pizza", "two small pizza please")]
        tagger = Mock()
        tagger.tag.side_effect = lambda tokens: ["O"] * len(tokens)
        rows = [{"id": "a", "audio": "a.wav", "text": "one pizza"}, {"id": "b", "audio": "b.wav", "text": "two large pizzas"}]
        report = evaluate_audio(rows, transcriber, tagger, menu=Menu.load(ROOT / "menus/demo.json"))
        self.assertEqual(report["examples"], 2)
        self.assertEqual(report["word_error_rate"], 3 / 5)
        self.assertIsNone(report["order_accuracy"])
        self.assertEqual(report["reference_clarification_rate"], 0)
        self.assertEqual(report["asr_added_clarifications"], 0)
        with self.assertRaises(ValueError):
            evaluate_audio(rows + rows, transcriber, tagger)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "a.wav"
            path.write_bytes(b"changed recording")
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluate_audio([{**rows[0], "audio_sha256": "incorrect"}], transcriber, tagger, temporary)

    @unittest.skipUnless(READY and importlib.util.find_spec("faster_whisper"), "Download the public recordings and cache Whisper first")
    def test_public_recordings(self):
        from voice_ordering.crf import load_model

        rows = read_jsonl(MANIFEST)[:3]
        report = evaluate_audio(rows, WhisperTranscriber(cache_dir=CACHE, offline=True), load_model(MODEL), MANIFEST.parent)
        self.assertEqual(report["examples"], 3)
        self.assertLess(report["word_error_rate"], 0.5)
        self.assertTrue(all(row["predicted"]["transcription"]["text"] for row in report["results"]))
        self.assertTrue(all("lines" in row["predicted"] for row in report["results"]))
