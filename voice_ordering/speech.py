"""Transcribe audio with Whisper and parse spoken orders."""

from pathlib import Path
from collections import Counter
from time import perf_counter
import hashlib
import re

from .menu import FOOD_ALIASES, Menu, phrase_key
from .orders import structure_order
from .text import normalize, tokenize

DEFAULT_WHISPER_MODEL = "large-v3-turbo"


def repetition_score(text):
    """Count excess words in four or more consecutive phrase repeats."""
    words = re.findall(r"\w+", normalize(text))
    score = 0
    for width in range(1, 9):
        for start in range(len(words) - 4 * width + 1):
            phrase = words[start:start + width]
            if width > 1 and len(set(phrase)) < 2 or width == 1 and phrase[0] in {"no", "yes", "uh", "um", "ah", "and", "one", "two"}:
                continue
            repeats = 1
            while words[start + repeats * width:start + (repeats + 1) * width] == phrase:
                repeats += 1
            if repeats >= 4:
                score = max(score, width * (repeats - 1))
    return score


def menu_hotwords(menu, tokenizer, budget=200, compact=False):
    """Fit menu names and aliases into Whisper's context budget."""
    names = [item["name"] for item in menu.items]
    if compact:
        bases = [re.sub(r"\s*\((?:small|medium|large|extra large|mild|spicy|hot|iced|cold)\)\s*$", "", name, flags=re.I) for name in names]
        names = list(dict.fromkeys(bases)) + names
    names.extend(alias for item in menu.items for alias in item.get("aliases", []))
    names.extend(alias for item in menu.items
                 for alias in FOOD_ALIASES.get(phrase_key(item["name"].split(" (")[0]), []))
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

    def __init__(self, model=DEFAULT_WHISPER_MODEL, device="auto", cache_dir="artifacts/whisper", offline=False, menu_hints=True, compute_type=None, vad_filter=False, menu_prompt=False, beam_size=5, compact_menu_hints=False, retry_low_confidence=False):
        """Configure local Whisper inference."""
        self.model_name = str(model)
        self.device = device
        self.cache_dir = str(cache_dir)
        self.offline = offline
        self.menu_hints = menu_hints
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self.menu_prompt = menu_prompt
        self.beam_size = beam_size
        self.compact_menu_hints = compact_menu_hints
        self.retry_low_confidence = retry_low_confidence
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
            self.compute_type = self.compute_type or ("int8" if self.device == "cpu" else "int8_float16" if "turbo" in self.model_name else "float16")
            self.model = WhisperModel(
                self.model_name, device=self.device,
                compute_type=self.compute_type,
                download_root=self.cache_dir, local_files_only=self.offline,
            )
        started = perf_counter()
        hotwords = menu_hotwords(menu, self.model.hf_tokenizer, compact=self.compact_menu_hints) if menu is not None and self.menu_hints else None
        def decode(hints):
            prompt = f"Restaurant order. Menu vocabulary: {hints}." if hints and self.menu_prompt else None
            parts, info = self.model.transcribe(
                str(path), language="en", task="transcribe", beam_size=self.beam_size,
                temperature=0.0, vad_filter=self.vad_filter, condition_on_previous_text=False,
                hotwords=None if prompt else hints, initial_prompt=prompt,
            )
            return [{"start": part.start, "end": part.end, "text": part.text.strip(),
                     "avg_logprob": getattr(part, "avg_logprob", None),
                     "no_speech_prob": getattr(part, "no_speech_prob", None)}
                    for part in parts if part.text.strip()], info

        def confidence(parts):
            scored = [part for part in parts if part["avg_logprob"] is not None]
            weights = [max(part["end"] - part["start"], 0.01) for part in scored]
            return sum(part["avg_logprob"] * weight for part, weight in zip(scored, weights)) / sum(weights) if weights else None

        segments, info = decode(hotwords)
        score = repetition_score(" ".join(part["text"] for part in segments))
        original_confidence = confidence(segments)
        low_confidence = self.retry_low_confidence and (not segments or original_confidence is not None and original_confidence < -0.8)
        repetition_retry = bool(hotwords and score)
        retry_reason = "repetition" if repetition_retry else "empty_or_low_confidence" if hotwords and low_confidence else None
        candidates = []
        if retry_reason:
            alternative, alternative_info = decode(None)
            alternate_score = repetition_score(" ".join(part["text"] for part in alternative))
            alternate_confidence = confidence(alternative)
            candidates = [{"text": " ".join(part["text"] for part in parts), "avg_logprob": confidence(parts)}
                          for parts in (segments, alternative)]
            stronger = (alternate_confidence is not None and
                        alternate_confidence > (original_confidence if original_confidence is not None else -0.8))
            speech = all(part["no_speech_prob"] is None or part["no_speech_prob"] < 0.6 for part in alternative)
            if alternative and speech and (alternate_score < score or low_confidence and stronger and alternate_score == 0):
                segments, info, hotwords = alternative, alternative_info, None
        return {
            "text": " ".join(part["text"] for part in segments),
            "language": info.language, "duration_seconds": info.duration,
            "transcription_seconds": perf_counter() - started,
            "model": self.model_name, "device": self.device,
            "vad_filter": self.vad_filter, "retained_audio_seconds": getattr(info, "duration_after_vad", info.duration),
            "compute_type": self.compute_type,
            "menu_hints": bool(hotwords), "repetition_retry": repetition_retry, "segments": segments,
            "menu_prompt": bool(hotwords and self.menu_prompt), "beam_size": self.beam_size,
            "compact_menu_hints": self.compact_menu_hints, "menu_vocabulary": hotwords,
            "retry_low_confidence": self.retry_low_confidence, "retry_reason": retry_reason,
            "decoding_candidates": candidates, "avg_logprob": confidence(segments),
        }


def parse_audio(path, transcriber, tagger, menu, menu_hints=True):
    """Turn a recording into a validated menu order."""
    transcription = transcriber.transcribe(path, menu=menu if menu_hints else None)
    tokens = tokenize(transcription["text"])
    tags = tagger.tag(tokens) if tokens else []
    return {"transcription": transcription, **structure_order(tokens, tags, menu, tagger)}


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


def turn_outcome(order):
    """Count an order or a specific answerable question as a handled turn."""
    if order["lines"] and order["status"] == "ready":
        return "ready_order"
    issues = order["issues"]
    questions = {(q["line"], q["field"]): q for q in order["clarifications"]}
    if order["lines"] and issues and all(issue["code"].startswith("missing_") for issue in issues):
        for issue in issues:
            field = issue.get("field", issue["code"].removeprefix("missing_"))
            question = questions.get((issue["line"], field))
            if not question or not question["question"] or (field != "quantity" and not question["choices"]):
                break
        else:
            return "specific_clarification"
    if (not any(line["menu_item_id"] for line in order["lines"]) and len(order["clarifications"]) == 1
            and order["clarifications"][0]["field"] == "confirm_item"
            and all(issue["code"] in {"no_items_recognized", "unknown_item", "unrecognized_text"} for issue in issues)):
        return "item_confirmation"
    if order["status"] in {"non_order", "menu_question"}:
        return order["status"]
    if any(q["field"] == "repeat" for q in order["clarifications"]):
        return "repeat_requested"
    return "other_unresolved"


def compare_turns(results):
    """Compare how the same parser handles ASR and reference text."""
    handled = {"ready_order", "specific_clarification"}
    pairs = Counter()
    for row in results:
        predicted = row["turn_outcomes"]["whisper"] in handled
        reference = row["turn_outcomes"]["reference"] in handled
        if predicted and reference:
            pairs["both_handled"] += 1
        elif reference:
            pairs["reference_only_handled"] += 1
        elif predicted:
            pairs["whisper_only_handled"] += 1
        else:
            pairs["neither_handled"] += 1
    summary = {}
    for key in ("whisper", "reference"):
        counts = Counter(row["turn_outcomes"][key] for row in results)
        count = sum(counts[status] for status in handled)
        actionable = count + counts["item_confirmation"]
        summary[key] = {"outcomes": dict(counts), "handled_turns": count, "handled_turn_rate": count / len(results),
                        "actionable_turns": actionable, "actionable_turn_rate": actionable / len(results)}
    return {
        **summary, "paired_counts": dict(pairs),
        "definition": "Ready orders and specific questions covering every missing field count as handled. "
                      "Actionable turns also include a distinct yes/no menu-item confirmation; the customer must answer before an item is selected. "
                      "Generic repeat requests and non-order turns are shown separately. All selected clips stay in the denominator. "
                      "Human-reviewed actions and final carts are needed to measure correctness.",
    }


def evaluate_audio(rows, transcriber, tagger, root=".", menu=None, previous=None):
    """Measure transcription and inspect parsed orders on real recordings."""
    if not rows or len({row["id"] for row in rows}) != len(rows) or any(not re.search(r"\w", row["text"]) for row in rows):
        raise ValueError("Audio references need unique IDs and nonempty transcripts")
    root = Path(root)
    cached = {row["id"]: row for row in previous["results"]} if previous else None
    if cached is not None and (len(cached) != len(previous["results"]) or set(cached) != {row["id"] for row in rows}):
        raise ValueError("Saved transcription IDs must match the audio cohort")
    results = []
    for row in rows:
        audio = root / row["audio"]
        if row.get("audio_sha256") and hashlib.sha256(audio.read_bytes()).hexdigest() != row["audio_sha256"]:
            raise ValueError(f"Audio checksum mismatch: {audio}")
        active_menu = menu or Menu.load(root / row["menu"])
        started = perf_counter()
        if cached is None:
            order = parse_audio(audio, transcriber, tagger, active_menu, row.get("menu_hints", True))
        else:
            source = cached[row["id"]]
            if source["reference_text"] != row["text"] or Path(source["audio"]).resolve() != audio.resolve():
                raise ValueError("Saved transcript reference or audio path differs")
            transcript = source["predicted"]["transcription"]
            tokens = tokenize(transcript["text"])
            order = {"transcription": transcript, **structure_order(tokens, tagger.tag(tokens) if tokens else [], active_menu, tagger)}
        seconds = perf_counter() - started
        transcript = order["transcription"]
        reference_tokens = tokenize(row["text"])
        reference_parse = structure_order(reference_tokens, tagger.tag(reference_tokens), active_menu, tagger)
        edits, words = word_errors(row["text"], transcript["text"])
        results.append({"id": row["id"], "audio": str(audio), "reference_text": row["text"],
                        "word_errors": edits, "reference_words": words,
                        "word_error_rate": edits / words, "pipeline_seconds": seconds,
                        "reference_parse": reference_parse, "predicted": order,
                        "turn_outcomes": {"whisper": turn_outcome(order), "reference": turn_outcome(reference_parse)}})
    edits, words = (sum(row[key] for row in results) for key in ("word_errors", "reference_words"))
    duration = sum(row["predicted"]["transcription"]["duration_seconds"] for row in results)
    seconds = sum(row["pipeline_seconds"] for row in results)
    report = {
        "examples": len(rows), "word_error_rate": edits / words,
        "word_errors": edits, "reference_words": words,
        "exact_transcript_accuracy": sum(row["word_errors"] == 0 for row in results) / len(rows),
        "audio_seconds": duration, "pipeline_seconds": seconds,
        "mean_pipeline_seconds": seconds / len(rows),
        "real_time_factor": seconds / duration if duration else None,
        "clarification_rate": sum(row["predicted"]["needs_clarification"] for row in results) / len(rows),
        "reference_clarification_rate": sum(row["reference_parse"]["needs_clarification"] for row in results) / len(rows),
        "asr_added_clarifications": sum(not row["reference_parse"]["needs_clarification"] and row["predicted"]["needs_clarification"] for row in results),
        "missing_required_field_clips": sum(any(issue["code"].startswith("missing_") for issue in row["predicted"]["issues"]) for row in results),
        "interpretation_issue_clips": sum(any(not issue["code"].startswith("missing_") for issue in row["predicted"]["issues"]) for row in results),
        "ready_order_clips": sum(bool(row["predicted"]["lines"]) and row["predicted"]["status"] == "ready" for row in results),
        "missing_fields_only_clips": sum(bool(row["predicted"]["lines"]) and bool(row["predicted"]["issues"]) and all(issue["code"].startswith("missing_") for issue in row["predicted"]["issues"]) for row in results),
        "dialogue_status_counts": dict(Counter(row["predicted"]["status"] for row in results)),
        "turns_with_ignored_spans": sum(bool(row["predicted"]["ignored_spans"]) for row in results),
        "turns_with_order_notes": sum(bool(row["predicted"]["notes"]) for row in results),
        "turns_with_notes_for_review": sum(any(note["requires_review"] for note in row["predicted"]["notes"]) for row in results),
        "turn_handling": compare_turns(results),
        "order_accuracy": None,
        "scope": "Selected audio manifest pipeline check; no human-labeled single-turn carts supplied. Clarification rate is not order accuracy. First clip timing includes Whisper model loading.",
        "normalization": "Word error rate ignores case and punctuation; number spellings are unchanged.",
        "results": results,
    }
    if cached is not None:
        report.update(timing_scope="Parser replay of frozen Whisper transcripts; no new inference or full-pipeline timing",
                      scope="Frozen Whisper transcript replay over the selected audio manifest; no human-labeled single-turn carts; dialogue status is diagnostic.",
                      mean_parsing_seconds=seconds / len(rows), pipeline_seconds=None,
                      mean_pipeline_seconds=None, real_time_factor=None)
        for row in results:
            row["parsing_seconds"] = row.pop("pipeline_seconds")
    return report
