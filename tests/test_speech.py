import io
import importlib.util
import json
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from voice_ordering.__main__ import main
from voice_ordering.menu import Menu
from voice_ordering.speech import WhisperTranscriber, menu_hotwords, repetition_score
from voice_ordering.data import read_jsonl, write_jsonl
from voice_ordering.whisper_training import (augment_audio, collate_audio, configure_generation,
                                            food_spans, load_audio_split, prepare_audio,
                                            validate_splits, weighted_token_loss)

ROOT = Path(__file__).resolve().parents[1]


class SpeechTests(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers")), "Install training dependencies")
    def test_training_targets_and_generation(self):
        import numpy as np
        import torch
        from transformers import WhisperConfig, WhisperForConditionalGeneration

        features = [{"input_features": np.zeros((80, 16), dtype=np.float32), "attention_mask": np.ones(16),
                     "labels": labels, "label_weights": weights}
                    for labels, weights in [([1, 3, 2], [1, 2, 1]), ([1, 4, 5, 2], [1, 2, 2, 1])]]
        batch = collate_audio(features, start_token=1)
        self.assertEqual(batch["labels"].tolist(), [[3, 2, -100], [4, 5, 2]])
        self.assertEqual(batch["label_weights"].tolist(), [[2, 1, 0], [2, 2, 1]])
        logits = torch.tensor([[[3., 0.], [0., 3.], [2., 2.]]], requires_grad=True)
        labels = torch.tensor([[0, 0, -100]])
        plain = weighted_token_loss(logits, labels, torch.ones((1, 3)))
        native = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1), ignore_index=-100)
        torch.testing.assert_close(plain, native)
        weighted = weighted_token_loss(logits, labels, torch.tensor([[1., 2., 99.]]))
        self.assertGreater(weighted.item(), plain.item())
        weighted.backward()
        self.assertEqual(logits.grad[0, 2].abs().sum().item(), 0)
        row = {"text": "uh one large pizza with cheese please", "menu": str(ROOT / "menus/demo.json")}
        selected = {row["text"][a:b] for a, b in food_spans(row, {})}
        self.assertTrue({"large", "pizza", "cheese"} <= selected)
        self.assertFalse({"uh", "with", "please"} & selected)
        config = WhisperConfig(vocab_size=40, d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
            max_source_positions=8, max_target_positions=16, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1, suppress_tokens=[], begin_suppress_tokens=[])
        model = WhisperForConditionalGeneration(config)
        model.config.forced_decoder_ids = [[1, 31]]
        model.generation_config.forced_decoder_ids = [[1, 31]]
        model.generation_config.no_timestamps_token_id = 31
        model.generation_config.is_multilingual = False
        configure_generation(model)
        self.assertIsNone(model.config.forced_decoder_ids)
        self.assertIsNone(model.generation_config.forced_decoder_ids)
        self.assertIsNone(model.generation_config.language)
        self.assertIsNone(model.generation_config.task)
        with torch.no_grad():
            generated = model.generate(torch.zeros(1, 80, 16), max_new_tokens=2)
        self.assertEqual(generated.shape[0], 1)

    def test_menu_vocabulary_budget(self):
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: SimpleNamespace(ids=text.split()))
        menu = Menu({"id": "vocabulary", "items": [
            {"id": "pizza", "name": "Hawaiian Pizza", "aliases": ["hawaiian pizza"]},
            {"id": "pasta", "name": "Linguine with Clam Sauce"},
        ]})
        self.assertEqual(menu_hotwords(menu, tokenizer, budget=3), "Hawaiian Pizza")
        self.assertEqual(menu_hotwords(menu, tokenizer, budget=10), "Hawaiian Pizza, Linguine with Clam Sauce")
        self.assertIsNone(menu_hotwords(menu, tokenizer, budget=0))
        burger = Menu({"id": "burger", "items": [{"id": "classic", "name": "Classic Burger"}]})
        self.assertIn("regular burger", menu_hotwords(burger, tokenizer, budget=10))
        variants = Menu({"id": "variants", "items": ["Green Curry (Mild)", "Green Curry (Spicy)", "Penne Marinara"]})
        compact = menu_hotwords(variants, tokenizer, budget=4, compact=True)
        self.assertEqual(compact, "Green Curry, Penne Marinara")
        dietary = Menu({"id": "diet", "items": ["Coffee (Decaf)", "Pizza (Gluten Free)"]})
        self.assertIn("(Decaf)", menu_hotwords(dietary, tokenizer, budget=20, compact=True))
        self.assertIn("(Gluten Free)", menu_hotwords(dietary, tokenizer, budget=20, compact=True))

    def test_transcription_and_input_errors(self):
        engine = Mock()
        engine.transcribe.side_effect = lambda *args, **kwargs: (
            iter([SimpleNamespace(start=0, end=2, text=" One burger, uh no,"),
                  SimpleNamespace(start=2, end=4, text=" make it two burgers.")]),
            SimpleNamespace(language="en", duration=4),
        )
        factory = Mock(return_value=engine)
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=factory)}):
            path = Path(temporary) / "order.wav"
            transcriber = WhisperTranscriber(device="cpu", offline=True)
            with self.assertRaises(FileNotFoundError):
                transcriber.transcribe(path)
            path.touch()
            with self.assertRaises(ValueError):
                transcriber.transcribe(path)
            factory.assert_not_called()
            path.write_bytes(b"audio")
            for _ in range(2):
                result = transcriber.transcribe(path)
                self.assertEqual(result["text"], "One burger, uh no, make it two burgers.")
                self.assertEqual(len(result["segments"]), 2)
                self.assertEqual(result["duration_seconds"], 4)
            self.assertEqual(factory.call_count, 1)
            self.assertEqual(factory.call_args.kwargs["compute_type"], "int8")
            transcriber.beam_size = 10
            self.assertEqual(transcriber.transcribe(path)["beam_size"], 10)
            self.assertEqual(engine.transcribe.call_args.kwargs["beam_size"], 10)
            self.assertFalse(engine.transcribe.call_args.kwargs["vad_filter"])
            with patch("ctranslate2.get_cuda_device_count", return_value=1):
                WhisperTranscriber(device="cuda").transcribe(path)
            self.assertEqual(factory.call_args.kwargs["compute_type"], "int8_float16")
            engine.hf_tokenizer = SimpleNamespace(encode=lambda text, **kwargs: SimpleNamespace(ids=text.split()))
            menu = Menu({"id": "vocabulary", "items": [{"id": "pizza", "name": "Hawaiian Pizza"}]})
            transcriber.transcribe(path, menu=menu)
            self.assertEqual(engine.transcribe.call_args.kwargs["hotwords"], "Hawaiian Pizza")
            self.assertIsNone(engine.transcribe.call_args.kwargs["initial_prompt"])
            transcriber.menu_prompt = True
            prompted = transcriber.transcribe(path, menu=menu)
            self.assertTrue(prompted["menu_prompt"])
            self.assertIsNone(engine.transcribe.call_args.kwargs["hotwords"])
            self.assertIn("Hawaiian Pizza", engine.transcribe.call_args.kwargs["initial_prompt"])
            transcriber.menu_prompt = False
            transcriber.transcribe(path)
            self.assertIsNone(engine.transcribe.call_args.kwargs["hotwords"])
            transcriber.menu_hints = False
            transcriber.transcribe(path, menu=menu)
            self.assertIsNone(engine.transcribe.call_args.kwargs["hotwords"])
            transcriber.menu_hints = True
            info = SimpleNamespace(language="en", duration=4)
            engine.transcribe.side_effect = [
                (iter([SimpleNamespace(start=0, end=4, text="chicken sandwich " * 6)]), info),
                (iter([SimpleNamespace(start=0, end=4, text="one chicken sandwich")]), info),
            ]
            result = transcriber.transcribe(path, menu=menu)
            self.assertEqual(result["text"], "one chicken sandwich")
            self.assertTrue(result["repetition_retry"])
            self.assertFalse(result["menu_hints"])
            self.assertIsNone(engine.transcribe.call_args.kwargs["hotwords"])
            self.assertEqual(repetition_score("one burger uh no make it two burgers"), 0)
            transcriber.retry_low_confidence = True
            def candidate(text, score, silence=0.01):
                return iter([SimpleNamespace(start=0, end=4, text=text, avg_logprob=score, no_speech_prob=silence)]), info
            for first, second, expected in (
                (candidate("uncertain words", -1.2), candidate("one pizza", -0.3), "one pizza"),
                (candidate("uncertain words", -1.2), candidate("worse words", -1.5), "uncertain words"),
                ((iter([]), info), candidate("one pizza", -0.3), "one pizza"),
                ((iter([]), info), candidate("phantom pizza", -0.3, 0.9), ""),
            ):
                engine.transcribe.side_effect = [first, second]
                result = transcriber.transcribe(path, menu=menu)
                self.assertEqual(result["text"], expected)
                self.assertEqual(result["retry_reason"], "empty_or_low_confidence")
                self.assertEqual(len(result["decoding_candidates"]), 2)
            self.assertGreater(repetition_score("biryani " * 6), 0)
            self.assertEqual(repetition_score("no no no no one burger"), 0)
            engine.transcribe.side_effect = ValueError("Invalid audio")
            with self.assertRaisesRegex(ValueError, "Invalid audio"):
                transcriber.transcribe(path)

    def test_training_split_and_gpu_requirement(self):
        import hashlib

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for index in range(8):
                content = f"recording {index}".encode()
                (root / f"{index}.wav").write_bytes(content)
                rows.append({"id": str(index), "task_id": str(index // 2), "audio": f"{index}.wav",
                             "menu": "menu.json", "text": "one pizza",
                             "audio_sha256": hashlib.sha256(content).hexdigest()})
            rows.append({**rows[0], "id": "duplicate", "task_id": "other-task"})
            manifest = root / "manifest.jsonl"
            write_jsonl(manifest, rows)
            prepare_audio([str(manifest)], root / "splits")
            training = load_audio_split(root / "splits/train.jsonl")
            validation = load_audio_split(root / "splits/validation.jsonl")
            validate_splits(training, validation)
            self.assertEqual(len(training) + len(validation), 8)
            self.assertFalse({r["group_id"] for r in training} & {r["group_id"] for r in validation})
            extra = {**training[0], "id": "new-training-clip", "audio": "new.wav"}
            (root / "new.wav").write_bytes(b"new training recording")
            extra["audio_sha256"] = hashlib.sha256(b"new training recording").hexdigest()
            related = {**extra, "id": "validation-related", "task_id": validation[0]["task_id"], "audio": "related.wav"}
            (root / "related.wav").write_bytes(b"related recording")
            related["audio_sha256"] = hashlib.sha256(b"related recording").hexdigest()
            write_jsonl(manifest, rows + [extra, related])
            prepare_audio([str(manifest)], root / "expanded", keep_validation=root / "splits/validation.jsonl")
            expanded = load_audio_split(root / "expanded/train.jsonl")
            kept = load_audio_split(root / "expanded/validation.jsonl")
            self.assertEqual(kept, validation)
            self.assertIn("new-training-clip", {r["id"] for r in expanded})
            self.assertNotIn("validation-related", {r["id"] for r in expanded})
            validate_splits(expanded, kept)
            from voice_ordering.audio_data import expand_training_audio
            fixture = b"parquet fixture"
            for shard in range(5):
                folder = root if shard == 0 else root / f"shard-{shard}"
                folder.mkdir(exist_ok=True)
                (folder / f"test-{shard:05d}-of-00006.parquet").write_bytes(fixture)
            def clip(identity, content=b"new human correction", **updates):
                return {"clip_id": identity, "clip_source": "manifest", "clip_kind": "main_corr",
                        "transcript": "no make it two pizzas", "audio_duration": 2,
                        "audio": {"bytes": content}, **updates}
            task = {"task_id": training[0]["task_id"], "restaurant": "test", "menu": '{"agent_menu": []}',
                    "clips": [clip("repair"), clip("tts", b"synthetic speech", clip_source="tts_filler"),
                              clip("post", b"trimmed correction", clip_kind="main_corr_post_revision"),
                              clip("unreliable", b"unreliable recording", timing_unreliable=True),
                              clip("duplicate", content=Path(training[0]["audio"]).read_bytes())]}
            blocked = {**task, "task_id": validation[0]["task_id"], "clips": [clip("held-out", b"validation task recording")]}
            same_audio = {**task, "task_id": "other-session-task", "clips": [clip("same", Path(validation[0]["audio"]).read_bytes()), clip("other", b"exclude entire task")]}
            with patch("pyarrow.parquet.read_table", return_value=SimpleNamespace(to_pylist=lambda: [task, blocked, same_audio])), \
                 patch("voice_ordering.audio_data.SHARD_HASHES", (hashlib.sha256(fixture).hexdigest(),) * 6):
                additional, report = expand_training_audio(training, validation, root, root / "human")
            self.assertEqual(report["added_examples"], 1)
            self.assertTrue(additional[-1]["id"].endswith("__repair"))
            validate_splits(additional, validation)
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate_splits(training, training[:1])
            (root / "0.wav").write_bytes(b"modified")
            split = "train" if any(row["id"] == "0" for row in training) else "validation"
            with self.assertRaisesRegex(ValueError, "Invalid audio"):
                load_audio_split(root / f"splits/{split}.jsonl")
            with patch.dict(sys.modules, {"ctranslate2": SimpleNamespace(get_cuda_device_count=lambda: 0),
                                         "faster_whisper": SimpleNamespace(WhisperModel=Mock())}):
                with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                    WhisperTranscriber(device="cuda").transcribe(root / "0.wav")

    @unittest.skipUnless(importlib.util.find_spec("faster_whisper"), "Install requirements.txt for audio decoding")
    def test_audio_decoder(self):
        from faster_whisper.audio import decode_audio

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "silence.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(2)
                audio.setsampwidth(2)
                audio.setframerate(8000)
                audio.writeframes(bytes(8000 * 2 * 2))
            decoded = decode_audio(str(path), sampling_rate=16000)
            self.assertEqual(len(decoded), 16000)
            self.assertFalse(decoded.any())
            import numpy as np
            original = np.full(16000, 0.2, dtype=np.float32)
            changed = augment_audio(original, np.random.default_rng(42))
            self.assertEqual(changed.shape, original.shape)
            self.assertFalse(np.array_equal(original, changed))
            self.assertTrue(np.all(original == np.float32(0.2)))
            self.assertTrue(np.all(np.abs(changed) <= 1))

    def test_audio_pipeline(self):
        cases = [
            ("can i have a 1 burger uh no make it 2 bugers and a large fry", False),
            ("Can I have one burger, a no, make it two burgers and a large fry?", False),
            ("One burger, uh no. Make it two burgers and a large fry.", False),
            ("one burger with uh", True),
            ("", True),
        ]
        for backend in ("crf", "bert"):
            for text, clarification in cases:
                with self.subTest(backend=backend, text=text), patch("voice_ordering.__main__.load_tagger") as loader, patch("voice_ordering.speech.WhisperTranscriber") as transcriber:
                    transcriber.return_value.transcribe.return_value = {"text": text}
                    loader.return_value.tag.side_effect = lambda tokens: ["O"] * len(tokens)
                    args = ["voice_ordering", "order", "--menu", str(ROOT / "menus/demo.json"), "--backend", backend, "--audio", "order.wav"]
                    with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as output:
                        main()
                    result = json.loads(output.getvalue())
                    self.assertEqual(result["transcription"]["text"], text)
                    self.assertEqual(result["needs_clarification"], clarification)
                    loader.assert_called_once_with(backend, None)
                    if not clarification:
                        self.assertEqual([(line["menu_item_id"], line["quantity"], line["size"]) for line in result["lines"]], [("burger", 2, "not mentioned"), ("fries", 1, "large")])
                    if not text:
                        self.assertEqual(result["lines"], [])
                        loader.return_value.tag.assert_not_called()
        with patch.object(sys, "argv", ["voice_ordering", "order", "--menu", "menu.json", "--audio", "order.wav", "--text", "burger"]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
