"""Transcribe audio with Whisper and parse spoken orders."""

from pathlib import Path
from time import perf_counter
import hashlib
import re

from .menu import Menu
from .orders import structure_order
from .text import normalize, tokenize

DEFAULT_WHISPER_MODEL = "base.en"


def repetition_score(text):
    """Count excess words in four or more consecutive phrase repeats."""
    words = re.findall(r"\w+", normalize(text))
    score = 0
    for width in range(2, 9):
        for start in range(len(words) - 4 * width + 1):
            phrase = words[start:start + width]
            if len(set(phrase)) < 2:
                continue
            repeats = 1
            while words[start + repeats * width:start + (repeats + 1) * width] == phrase:
                repeats += 1
            if repeats >= 4:
                score = max(score, width * (repeats - 1))
    return score


def menu_hotwords(menu, tokenizer, budget=200):
    """Fit menu names and aliases into Whisper's context budget."""
    names = [item["name"] for item in menu.items]
    names.extend(alias for item in menu.items for alias in item.get("aliases", []))
    selected, seen = [], set()
    for name in names:
        key = normalize(name)
        if key in seen:
            continue
        seen.add(key)
        candidate = ", ".join([*selected, name])
        if len(tokenizer.encode(" " + candidate, add_special_tokens=False).ids) <= budget:
            selected.append(name)
    return ", ".join(selected) or None


class WhisperTranscriber:
    """Reuse a Whisper model across audio files."""

    def __init__(self, model=DEFAULT_WHISPER_MODEL, device="auto", cache_dir="artifacts/whisper", offline=False, menu_hints=True):
        """Configure local Whisper inference."""
        self.model_name = str(model)
        self.device = device
        self.cache_dir = str(cache_dir)
        self.offline = offline
        self.menu_hints = menu_hints
        self.model = None

    def transcribe(self, path, menu=None):
        """Transcribe one English audio file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if not path.stat().st_size:
            raise ValueError(f"Audio file is empty: {path}")
        if self.model is None:
            try:
                import ctranslate2
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError("Install dependencies: python -m pip install -r requirements.txt") from exc
            if self.device == "auto":
                self.device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
            if self.device == "cuda" and not ctranslate2.get_cuda_device_count():
                raise RuntimeError("CUDA was requested but no NVIDIA GPU is accessible")
            self.model = WhisperModel(
                self.model_name, device=self.device,
                compute_type="int8" if self.device == "cpu" else "float16",
                download_root=self.cache_dir, local_files_only=self.offline,
            )
        started = perf_counter()
        hotwords = menu_hotwords(menu, self.model.hf_tokenizer) if menu is not None and self.menu_hints else None
        def decode(hints):
            parts, info = self.model.transcribe(
                str(path), language="en", task="transcribe", beam_size=5,
                temperature=0.0, vad_filter=True, condition_on_previous_text=False,
                hotwords=hints,
            )
            return [{"start": part.start, "end": part.end, "text": part.text.strip()}
                    for part in parts if part.text.strip()], info

        segments, info = decode(hotwords)
        score = repetition_score(" ".join(part["text"] for part in segments))
        retried = bool(hotwords and score)
        if retried:
            alternative, alternative_info = decode(None)
            if alternative and repetition_score(" ".join(part["text"] for part in alternative)) < score:
                segments, info, hotwords = alternative, alternative_info, None
        return {
            "text": " ".join(part["text"] for part in segments),
            "language": info.language, "duration_seconds": info.duration,
            "transcription_seconds": perf_counter() - started,
            "model": self.model_name, "device": self.device,
            "menu_hints": bool(hotwords), "repetition_retry": retried, "segments": segments,
        }


def parse_audio(path, transcriber, tagger, menu):
    """Turn a recording into a validated menu order."""
    transcription = transcriber.transcribe(path, menu=menu)
    tokens = tokenize(transcription["text"])
    tags = tagger.tag(tokens) if tokens else []
    return {"transcription": transcription, **structure_order(tokens, tags, menu)}


def word_errors(reference, hypothesis):
    """Count word edits after ignoring case and punctuation."""
    reference, hypothesis = (re.findall(r"\w+(?:'\w+)*", normalize(text)) for text in (reference, hypothesis))
    previous = list(range(len(hypothesis) + 1))
    for index, word in enumerate(reference, 1):
        current = [index]
        for other, guess in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[other] + 1, previous[other - 1] + (word != guess)))
        previous = current
    return previous[-1], len(reference)


def evaluate_audio(rows, transcriber, tagger, root=".", menu=None):
    """Measure transcription and inspect parsed orders on real recordings."""
    if not rows or len({row["id"] for row in rows}) != len(rows) or any(not re.search(r"\w", row["text"]) for row in rows):
        raise ValueError("Audio references need unique IDs and nonempty transcripts")
    root = Path(root)
    results = []
    for row in rows:
        audio = root / row["audio"]
        if row.get("audio_sha256") and hashlib.sha256(audio.read_bytes()).hexdigest() != row["audio_sha256"]:
            raise ValueError(f"Audio checksum mismatch: {audio}")
        active_menu = menu or Menu.load(root / row["menu"])
        started = perf_counter()
        order = parse_audio(audio, transcriber, tagger, active_menu)
        seconds = perf_counter() - started
        transcript = order["transcription"]
        reference_tokens = tokenize(row["text"])
        reference_parse = structure_order(reference_tokens, tagger.tag(reference_tokens), active_menu)
        edits, words = word_errors(row["text"], transcript["text"])
        results.append({"id": row["id"], "audio": str(audio), "reference_text": row["text"],
                        "word_errors": edits, "reference_words": words,
                        "word_error_rate": edits / words, "pipeline_seconds": seconds,
                        "reference_parse": reference_parse, "predicted": order})
    edits, words = (sum(row[key] for row in results) for key in ("word_errors", "reference_words"))
    duration = sum(row["predicted"]["transcription"]["duration_seconds"] for row in results)
    seconds = sum(row["pipeline_seconds"] for row in results)
    return {
        "examples": len(rows), "word_error_rate": edits / words,
        "word_errors": edits, "reference_words": words,
        "exact_transcript_accuracy": sum(row["word_errors"] == 0 for row in results) / len(rows),
        "audio_seconds": duration, "pipeline_seconds": seconds,
        "mean_pipeline_seconds": seconds / len(rows),
        "real_time_factor": seconds / duration if duration else None,
        "clarification_rate": sum(row["predicted"]["needs_clarification"] for row in results) / len(rows),
        "reference_clarification_rate": sum(row["reference_parse"]["needs_clarification"] for row in results) / len(rows),
        "asr_added_clarifications": sum(not row["reference_parse"]["needs_clarification"] and row["predicted"]["needs_clarification"] for row in results),
        "order_accuracy": None,
        "scope": "Single-turn audio pipeline check. Source carts require multi-turn dialogue; clarification rate is not order accuracy. First clip timing includes Whisper model loading.",
        "normalization": "Word error rate ignores case and punctuation; number spellings are unchanged.",
        "results": results,
    }
