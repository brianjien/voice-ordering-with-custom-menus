"""Train and run the CRF order extractor."""

import json
import hashlib
import time
from importlib.metadata import version
from pathlib import Path

import pycrfsuite
from sklearn_crfsuite import CRF

from .evaluation import evaluate_records, validate_examples
from .schema import SCHEMA_VERSION
from .text import TOKEN, FeatureExtractor, build_lexicon_counts, entities


def train(train_rows, dev_rows, output_dir, max_iterations=150, c1=0.1, c2=0.1, rare_weight=4):
    """Train and evaluate a CRF."""
    started = time.perf_counter()
    validate_examples(train_rows)
    validate_examples(dev_rows)
    if not train_rows or not dev_rows:
        raise ValueError("Training and development sets must be nonempty")
    if type(rare_weight) is not int or rare_weight < 1:
        raise ValueError("Rare-label weight must be a positive integer")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.crfsuite"
    counts = build_lexicon_counts(train_rows)
    config = {"version": 3, "lexicon": {phrase: sorted(fields) for phrase, fields in counts.items()}, "counts": counts}
    extractor = FeatureExtractor(config["lexicon"], config["version"], config["counts"])
    model = CRF(
        algorithm="lbfgs", c1=c1, c2=c2,
        max_iterations=max_iterations, all_possible_transitions=True,
        model_filename=str(model_path),
    )
    training_features = [extractor(row["tokens"]) for row in train_rows]
    weights = [rare_weight if any(tag in {"B-STYLE", "B-NOT_MODIFIER"} for tag in row["tags"]) else 1 for row in train_rows]
    model.fit(
        [sequence for sequence, weight in zip(training_features, weights) for _ in range(weight)],
        [row["tags"] for row, weight in zip(train_rows, weights) for _ in range(weight)],
    )
    model_path.with_suffix(".features.json").write_text(json.dumps(config, sort_keys=True) + "\n", encoding="utf-8")
    tagger = load_model(model_path)
    predictions = [tagger.tag(row["tokens"]) for row in dev_rows]
    prediction_rows = [{"id": row["id"], "tokens": row["tokens"], "predicted": tags}
                       for row, tags in zip(dev_rows, predictions, strict=True)]
    report = evaluate_records(dev_rows, prediction_rows)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "model": "linear-chain CRF", "algorithm": "lbfgs", "c1": c1, "c2": c2,
        "feature_version": config["version"], "lexicon_phrases": len(config["lexicon"]),
        "rare_weight": rare_weight, "oversampled_fields": ["STYLE", "NOT_MODIFIER"],
        "fit_examples": sum(weights),
        "schema_version": SCHEMA_VERSION,
        "max_iterations": max_iterations, "train_examples": len(train_rows),
        "validation_examples": len(dev_rows), "labels": sorted(tagger.labels()),
        "scope": "token spans only; no order grouping, menu resolution, or audio",
        "training_and_evaluation_seconds": time.perf_counter() - started,
        "input_sha256": {
            "train": hashlib.sha256(json.dumps(train_rows, sort_keys=True).encode()).hexdigest(),
            "validation": hashlib.sha256(json.dumps(dev_rows, sort_keys=True).encode()).hexdigest(),
        },
        "packages": {name: version(name) for name in ("sklearn-crfsuite", "python-crfsuite", "scikit-learn")},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "validation_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row, tags in zip(dev_rows, predictions, strict=True):
            handle.write(json.dumps({"id": row["id"], "text": row["text"], "tokens": row["tokens"], "gold": row["tags"], "predicted": tags}) + "\n")
    return report


class CRFTagger:
    """Load CRF weights and features."""

    def __init__(self, path):
        """Load a trained CRF."""
        self.tagger = pycrfsuite.Tagger()
        self.tagger.open(str(path))
        config_path = Path(path).with_suffix(".features.json")
        metadata_path = Path(path).with_name("metadata.json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        if not config_path.exists() and metadata.get("feature_version", 1) > 1:
            raise FileNotFoundError(f"Missing feature configuration: {config_path}")
        config = json.loads(config_path.read_text()) if config_path.exists() else {"version": 1}
        self.extractor = FeatureExtractor(config.get("lexicon"), config["version"], config.get("counts"))

    def tag(self, tokens):
        """Label the original tokens."""
        return self.tagger.tag(self.extractor(tokens)) if tokens else []

    def labels(self):
        """List trained labels."""
        return self.tagger.labels()


def load_model(path):
    """Load a saved CRF tagger."""
    return CRFTagger(path)


def predict(tagger, text):
    """Extract labeled text spans."""
    matches = list(TOKEN.finditer(text))
    tokens = [match.group() for match in matches]
    tags = tagger.tag(tokens)
    spans = []
    for field, start, end in entities(tags):
        char_start, char_end = matches[start].start(), matches[end - 1].end()
        spans.append({"field": field, "text": text[char_start:char_end], "start": char_start, "end": char_end})
    return {"text": text, "tokens": tokens, "tags": tags, "entities": spans}
