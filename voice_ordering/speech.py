"""Transcribe audio with Whisper and parse spoken orders."""

from pathlib import Path
from time import perf_counter

from .orders import structure_order
from .text import tokenize


class WhisperTranscriber:
    """Reuse a Whisper model across audio files."""

    def __init__(self, model="base.en", device="cpu", cache_dir="artifacts/whisper", offline=False):
        """Configure local Whisper inference."""
        self.model_name = str(model)
        self.device = device
        self.cache_dir = str(cache_dir)
        self.offline = offline
        self.model = None

    def transcribe(self, path):
        """Transcribe one English audio file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if not path.stat().st_size:
            raise ValueError(f"Audio file is empty: {path}")
        if self.model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError("Install dependencies: python -m pip install -r requirements.txt") from exc
            self.model = WhisperModel(
                self.model_name, device=self.device,
                compute_type="int8" if self.device == "cpu" else "float16",
                download_root=self.cache_dir, local_files_only=self.offline,
            )
        started = perf_counter()
        segments, info = self.model.transcribe(
            str(path), language="en", task="transcribe", beam_size=5,
            temperature=0.0, vad_filter=True, condition_on_previous_text=False,
        )
        segments = [{"start": part.start, "end": part.end, "text": part.text.strip()}
                    for part in segments if part.text.strip()]
        return {
            "text": " ".join(part["text"] for part in segments),
            "language": info.language, "duration_seconds": info.duration,
            "transcription_seconds": perf_counter() - started,
            "model": self.model_name, "segments": segments,
        }


def parse_audio(path, transcriber, tagger, menu):
    """Turn a recording into a validated menu order."""
    transcription = transcriber.transcribe(path)
    tokens = tokenize(transcription["text"])
    tags = tagger.tag(tokens) if tokens else []
    return {"transcription": transcription, **structure_order(tokens, tags, menu)}
