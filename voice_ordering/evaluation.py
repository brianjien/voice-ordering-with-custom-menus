"""Score word-level predictions."""

from .schema import LABELS
from .text import entities


def validate_examples(rows):
    """Validate token lengths and BIO labels."""
    for row in rows:
        tokens, tags = row["tokens"], row["tags"]
        if not tokens or len(tokens) != len(tags):
            raise ValueError(f"Invalid token/tag lengths: {row.get('id')}")
        previous = "O"
        for tag in tags:
            if tag not in LABELS:
                raise ValueError(f"Invalid BIO tag: {tag}")
            if tag.startswith("I-") and previous not in {f"B-{tag[2:]}", tag}:
                raise ValueError(f"Invalid BIO transition: {previous} -> {tag}")
            previous = tag


def evaluate(gold, predictions):
    """Score exact spans and label sequences."""
    if not gold or len(gold) != len(predictions):
        raise ValueError("Evaluation requires equal, nonempty sets of sequences")
    true, predicted = set(), set()
    exact = 0
    for index, (reference, guess) in enumerate(zip(gold, predictions, strict=True)):
        if len(reference) != len(guess):
            raise ValueError("Prediction token length differs from reference")
        if any(tag not in LABELS for tag in [*reference, *guess]):
            raise ValueError("Unknown label in evaluation")
        true.update((index, *span) for span in entities(reference))
        predicted.update((index, *span) for span in entities(guess))
        exact += list(reference) == list(guess)

    def score(reference, guess):
        matched = len(reference & guess)
        precision = matched / len(guess) if guess else 0.0
        recall = matched / len(reference) if reference else 0.0
        return {
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": len(reference),
        }

    return {
        "examples": len(gold),
        "exact_tag_sequence_accuracy": exact / len(gold),
        "target_exact_tag_sequence_accuracy": 0.8,
        "target_met": exact / len(gold) >= 0.8,
        "entity_micro": score(true, predicted),
        "per_field": {
            field: score({x for x in true if x[1] == field}, {x for x in predicted if x[1] == field})
            for field in sorted({x[1] for x in true | predicted})
        },
    }


def evaluate_records(rows, prediction_rows):
    """Match prediction IDs and score labels."""
    validate_examples(rows)
    references = {row["id"]: row for row in rows}
    predictions = {row["id"]: row for row in prediction_rows}
    if len(references) != len(rows) or len(predictions) != len(prediction_rows):
        raise ValueError("Duplicate example IDs")
    if references.keys() != predictions.keys():
        raise ValueError("Prediction IDs must exactly match the gold split")
    tags = []
    for row in rows:
        prediction = predictions[row["id"]]
        if prediction["tokens"] != row["tokens"]:
            raise ValueError(f"Prediction tokens differ for {row['id']}")
        tags.append(prediction["predicted"])
    return evaluate([row["tags"] for row in rows], tags)
