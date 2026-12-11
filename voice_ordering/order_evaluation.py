"""Evaluate structured menu orders."""

import json

from .orders import structure_order
from .menu import NOT_MENTIONED
from .text import tokenize


def canonical_order(lines):
    """Normalize line and customization order."""
    normalized = {}
    for line in lines:
        count = line.get("quantity")
        if not isinstance(line.get("menu_item_id"), str) or not (count == NOT_MENTIONED or type(count) is int and count > 0):
            raise ValueError("Canonical orders need menu IDs and positive integer quantities")
        customizations = [{**option, **({"amount": option.get("amount", "regular")} if option.get("action") == "add" else {})} for option in line.get("customizations", [])]
        entry = {"menu_item_id": line["menu_item_id"], "size": line.get("size"),
                 "customizations": sorted(customizations, key=lambda option: json.dumps(option, sort_keys=True))}
        for field in ("style", "container", "volume"):
            if line.get(field) is not None:
                entry[field] = line[field]
        if line.get("excluded_styles"):
            entry["excluded_styles"] = sorted(line["excluded_styles"])
        for field in ("options", "excluded_options"):
            if line.get(field):
                entry[field] = {key: sorted(value) if isinstance(value, list) else value for key, value in line[field].items()}
        if count == NOT_MENTIONED:
            entry["quantity"] = count
        key = json.dumps(entry, sort_keys=True)
        if key not in normalized:
            normalized[key] = {**entry, "quantity": 0}
        if count == NOT_MENTIONED:
            normalized[key]["quantity"] = count
        else:
            normalized[key]["quantity"] += count
    return [normalized[key] for key in sorted(normalized)]


def evaluate_orders(rows, menu, tagger=None, predictions=None):
    """Score complete structured development orders."""
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Order references need unique IDs and at least one row")
    by_id = {row["id"]: row for row in predictions} if predictions is not None else None
    if by_id is not None and (len(by_id) != len(predictions) or set(by_id) != {row["id"] for row in rows}):
        raise ValueError("Prediction IDs must exactly match order references")
    if by_id is None and tagger is None:
        raise ValueError("Provide a tagger or word predictions")
    results = []
    for row in rows:
        tokens = tokenize(row["text"])
        if by_id is not None:
            prediction = by_id[row["id"]]
            if prediction["tokens"] != tokens:
                raise ValueError(f"Prediction tokens differ for {row['id']}")
            tags = prediction["predicted"]
        else:
            tags = tagger.tag(tokens)
        order = structure_order(tokens, tags, menu, tagger)
        reference = canonical_order(row["lines"])
        try:
            slots_correct = canonical_order(order["lines"]) == reference
        except ValueError:
            slots_correct = False
        parse_correct = slots_correct and order["needs_clarification"] == row.get("needs_clarification", False)
        correct = not order["needs_clarification"] and slots_correct
        results.append({"id": row["id"], "correct": correct, "parse_correct": parse_correct, "reference": row["lines"], "predicted": order})
    return {
        "examples": len(results),
        "exact_order_accuracy": sum(row["correct"] for row in results) / len(results),
        "exact_parse_accuracy": sum(row["parse_correct"] for row in results) / len(results),
        "output_contract": "explicit-missing-fields-v2; complete orders and correct clarification decisions scored separately",
        "clarification_rate": sum(row["predicted"]["needs_clarification"] for row in results) / len(results),
        "evaluation_type": "hand-authored text development examples",
        "results": results,
    }
