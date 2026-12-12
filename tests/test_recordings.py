import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from voice_ordering.data import read_jsonl, write_jsonl
from voice_ordering.audio_sets import AIC_REPO, paired_menu_match, prepare_tests
from voice_ordering.menu import Menu
from voice_ordering.speech import DEFAULT_WHISPER_MODEL, WhisperTranscriber, evaluate_audio, word_errors

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/raw/doordash/manifest.jsonl"
CACHE = ROOT / "artifacts/whisper"
MODEL = ROOT / "artifacts/crf/model.crfsuite"
READY = MANIFEST.exists() and MODEL.exists() and any(CACHE.glob(f"models--*--faster-whisper-{DEFAULT_WHISPER_MODEL}/snapshots/*/model.bin"))


class RecordingTests(unittest.TestCase):
    def test_food_scope_and_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for index, values in enumerate([
                {"text": "uh a mystery pizza no make it two", "menu_type": "pizza"},
                {"text": "uh the regular one", "menu_type": "taco"},
                {"text": "one Whopper", "menu_type": "burger", "restaurant": "Burger King"},
                {"text": "one Dominos pizza", "menu_type": "pizza", "restaurant": "Domino's"},
                {"text": "one Big Mac", "menu_type": "burger"},
                {"text": "one Whopper", "menu_type": "burger", "restaurant": "McDonald's"},
                {"text": "one crunchwrap supreme", "menu_type": "taco", "source": AIC_REPO, "id": "aic_c4ec20f6"},
                {"text": "repair my laptop"},
                {"text": "pizza", "task_id": "training-task"},
            ]):
                audio = root / f"{index}.wav"
                audio.write_bytes(str(index).encode())
                rows.append({"id": str(index), "audio": audio.name, **values})
            source = root / "source.jsonl"
            write_jsonl(source, rows + [{**rows[0], "id": "duplicate"}])
            excluded = root / "training.jsonl"
            write_jsonl(excluded, [rows[-1]])
            target = root / "test.jsonl"
            summary = prepare_tests([source], target, ROOT / "menus", [excluded])
            selected = read_jsonl(target)
            self.assertEqual([row["id"] for row in selected], ["2", "3", "aic_c4ec20f6"])
            self.assertEqual([Path(row["menu"]).stem for row in selected], ["burger_king", "dominos", "tacos"])
            self.assertEqual(summary["review_or_excluded"], 7)
            self.assertEqual(len(read_jsonl(source)), 10)
            self.assertEqual(json.loads(target.with_suffix(".selection.json").read_text())["selected"], 3)
            self.assertTrue(paired_menu_match(
                {"id": "demo__main", "task_id": "demo", "text": "one Whopper"},
                {"decision_tree": json.dumps({"nodes": {"main": {"item_name": "Whopper"}}})},
                Menu({"id": "burger_king", "items": ["Whopper"]})))
            self.assertFalse(paired_menu_match(
                {"id": "demo__main", "task_id": "demo", "text": "one Whopper"},
                {"decision_tree": json.dumps({"nodes": {"main": {"item_name": "Whopper"}}})},
                Menu({"id": "mcdonalds", "items": ["Big Mac"]})))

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
        self.assertEqual(report["reference_clarification_rate"], 0.5)
        self.assertEqual(report["asr_added_clarifications"], 0)
        handling = report["turn_handling"]
        self.assertEqual(handling["whisper"]["outcomes"], {"specific_clarification": 1, "ready_order": 1})
        self.assertEqual(handling["reference"]["handled_turns"], 2)
        self.assertEqual(handling["paired_counts"], {"both_handled": 2})
        # A wrong size can still look structurally ready in the replay.
        self.assertNotEqual(report["results"][1]["predicted"]["lines"], report["results"][1]["reference_parse"]["lines"])
        replay = evaluate_audio(rows, None, tagger, menu=Menu.load(ROOT / "menus/demo.json"), previous=report)
        self.assertEqual(replay["word_error_rate"], report["word_error_rate"])
        self.assertIsNone(replay["mean_pipeline_seconds"])
        self.assertIn("mean_parsing_seconds", replay)
        changed = json.loads(json.dumps(report))
        changed["results"][0]["reference_text"] = "different reference"
        with self.assertRaisesRegex(ValueError, "differs"):
            evaluate_audio(rows, None, tagger, menu=Menu.load(ROOT / "menus/demo.json"), previous=changed)
        with self.assertRaises(ValueError):
            evaluate_audio(rows + rows, transcriber, tagger)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "a.wav"
            path.write_bytes(b"changed recording")
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluate_audio([{**rows[0], "audio_sha256": "incorrect"}], transcriber, tagger, temporary)

    def test_repeat_requests_are_reported_separately(self):
        transcriber = Mock()
        transcriber.transcribe.return_value = {"text": "one splorf", "duration_seconds": 2}
        tagger = Mock()
        tagger.tag.side_effect = lambda tokens: ["O"] * len(tokens)
        report = evaluate_audio([{"id": "a", "audio": "a.wav", "text": "one burger"}],
                                transcriber, tagger, menu=Menu.load(ROOT / "menus/demo.json"))
        handling = report["turn_handling"]
        self.assertEqual(handling["whisper"]["outcomes"], {"repeat_requested": 1})
        self.assertEqual(handling["whisper"]["handled_turns"], 0)
        self.assertEqual(handling["paired_counts"], {"reference_only_handled": 1})
        transcriber.transcribe.return_value = {"text": "Penny Marinara", "duration_seconds": 2}
        report = evaluate_audio([{"id": "b", "audio": "b.wav", "text": "Penne Marinara"}], transcriber, tagger,
                                menu=Menu({"id": "pasta", "items": ["Penne Marinara", "Panna Cotta"]}))
        self.assertEqual(report["turn_handling"]["whisper"]["outcomes"], {"item_confirmation": 1})
        self.assertEqual(report["turn_handling"]["whisper"]["handled_turns"], 0)
        self.assertEqual(report["turn_handling"]["whisper"]["actionable_turns"], 1)

    @unittest.skipUnless(READY and importlib.util.find_spec("faster_whisper"), "Download the public recordings and cache Whisper first")
    def test_public_recordings(self):
        from voice_ordering.crf import load_model

        rows = read_jsonl(MANIFEST)[:3]
        report = evaluate_audio(rows, WhisperTranscriber(cache_dir=CACHE, offline=True), load_model(MODEL), MANIFEST.parent)
        self.assertEqual(report["examples"], 3)
        self.assertLess(report["word_error_rate"], 0.5)
        self.assertTrue(all(row["predicted"]["transcription"]["text"] for row in report["results"]))
        self.assertTrue(all("lines" in row["predicted"] for row in report["results"]))
