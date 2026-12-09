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
from voice_ordering.speech import WhisperTranscriber

ROOT = Path(__file__).resolve().parents[1]


class SpeechTests(unittest.TestCase):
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
            transcriber = WhisperTranscriber(offline=True)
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
            engine.transcribe.side_effect = ValueError("Invalid audio")
            with self.assertRaisesRegex(ValueError, "Invalid audio"):
                transcriber.transcribe(path)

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
                        self.assertEqual([(line["menu_item_id"], line["quantity"], line["size"]) for line in result["lines"]], [("burger", 2, None), ("fries", 1, "large")])
                    if not text:
                        self.assertEqual(result["lines"], [])
                        loader.return_value.tag.assert_not_called()
        with patch.object(sys, "argv", ["voice_ordering", "order", "--menu", "menu.json", "--audio", "order.wav", "--text", "burger"]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
