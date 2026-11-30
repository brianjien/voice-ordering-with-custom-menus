"""Prepare shared order datasets."""

import json
import hashlib
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .download import FOOD_REVISION, PIZZA_REVISION
from .schema import ALIASES, SCHEMA_VERSION, field_name, label_map
from .synthetic import GENERATOR_VERSION, generate
from .text import entities, normalize, tokenize


ITEM_HEADS = {
    "BURRITO_ORDER": ("burrito", "burritos"),
    "BURRITO_BOWL_ORDER": ("burrito bowl", "burrito bowls", "bowl", "bowls"),
    "QUESADILLA_ORDER": ("quesadilla", "quesadillas"),
    "TACO_ORDER": ("taco", "tacos"),
    "SALAD_ORDER": ("salad", "salads"),
    "SANDWICH_ORDER": ("sandwich", "sandwiches", "sub", "subs"),
}


def parse_trees(annotation):
    """Parse annotation trees."""
    pieces = re.findall(r"\(|\)|[^\s()]+", annotation)
    position = 0

    def node():
        nonlocal position
        if position >= len(pieces) or pieces[position] != "(":
            raise ValueError("malformed_tree")
        position += 1
        if position >= len(pieces) or pieces[position] in {"(", ")"}:
            raise ValueError("malformed_tree")
        label = pieces[position]
        position += 1
        children = []
        while position < len(pieces) and pieces[position] != ")":
            if pieces[position] == "(":
                children.append(node())
            else:
                children.append(pieces[position])
                position += 1
        if position >= len(pieces):
            raise ValueError("malformed_tree")
        position += 1
        return label, children

    roots = []
    while position < len(pieces):
        roots.append(node())
    if not roots:
        raise ValueError("empty_tree")
    return roots


def leaf_slots(tree, negated=False):
    """Read labeled leaf phrases."""
    label, children = tree
    negated = negated or label == "NOT"
    if all(isinstance(child, str) for child in children):
        if not children:
            raise ValueError("empty_slot")
        field = field_name(label, negated)
        return [(field, tokenize(" ".join(children)))]
    if any(isinstance(child, str) for child in children):
        raise ValueError("mixed_tree_not_topalias")
    result = []
    for child in children:
        qualifier_negation = negated and label in {"COMPLEX", "COMPLEX_TOPPING"} and any(
            nested[0] == "QUANTITY" for nested in children
        )
        result.extend(leaf_slots(child, negated and (not qualifier_negation or child[0] == "QUANTITY")))
    return result


def align_slots(tokens, slots):
    """Align phrases to transcript tokens."""
    source = [normalize(token) for token in tokens]
    candidates = []
    for _, words in slots:
        target = [normalize(word) for word in words]
        candidates.append([
            (i, i + len(target))
            for i in range(len(source) - len(target) + 1)
            if source[i:i + len(target)] == target
        ])
    solutions = []

    def search(index, end, path):
        if len(solutions) >= 2:
            return
        if index == len(slots):
            solutions.append(path)
            return
        for start, stop in candidates[index]:
            if start >= end:
                search(index + 1, stop, [*path, (start, stop)])

    search(0, 0, [])
    if not solutions:
        raise ValueError("unaligned_slots")
    if len(solutions) != 1:
        raise ValueError("ambiguous_alignment")
    return solutions[0]


def convert(row, source, example_id):
    """Convert FoodOrdering annotations to BIO labels."""
    text = row["SRC"]
    tokens = tokenize(text)
    roots = parse_trees(row["TOPALIAS"])
    grouped = [leaf_slots(root) for root in roots]
    slots = [slot for group in grouped for slot in group]
    if not tokens or not slots:
        raise ValueError("empty_example")
    locations = align_slots(tokens, slots)
    tags = ["O"] * len(tokens)
    for (field, _), (start, end) in zip(slots, locations, strict=True):
        tags[start:end] = [f"B-{field}"] + [f"I-{field}"] * (end - start - 1)


    slot_index = 0
    previous_end = 0
    normalized = [normalize(token) for token in tokens]
    weak_items = 0
    for root, group in zip(roots, grouped, strict=True):
        next_index = slot_index + len(group)
        region_end = locations[next_index][0] if next_index < len(locations) else len(tokens)
        matches = []
        has_named_item = any(field == "ITEM" for field, _ in group)
        for alias in ITEM_HEADS.get(root[0], ()):
            words = tokenize(alias)
            for i in range(previous_end, region_end - len(words) + 1):
                end = i + len(words)
                if normalized[i:end] == words and all(t == "O" for t in tags[i:end]):
                    matches.append((i, end))
        
        maximal = [m for m in set(matches) if not any(
            other != m and other[0] <= m[0] and other[1] >= m[1]
            for other in matches
        )]
        if len(maximal) > 1:
            raise ValueError("ambiguous_item_head")
        if maximal:
            start, end = maximal[0]
            if has_named_item:


                if start > 0 and tags[start - 1] in {"B-ITEM", "I-ITEM"}:
                    tags[start:end] = ["I-ITEM"] * (end - start)
                    weak_items += 1
                elif end < len(tags) and tags[end] == "B-ITEM":
                    tags[start:end] = ["B-ITEM"] + ["I-ITEM"] * (end - start - 1)
                    tags[end] = "I-ITEM"
                    weak_items += 1
            else:
                tags[start:end] = ["B-ITEM"] + ["I-ITEM"] * (end - start - 1)
                weak_items += 1
        previous_end = locations[next_index - 1][1]
        slot_index = next_index
    return {
        "id": example_id, "source": source, "text": text,
        "tokens": tokens, "tags": tags, "weak_item_heads": weak_items,
        "schema_version": SCHEMA_VERSION,
    }


def convert_pizza(row, split, example_id):
    """Convert PIZZA annotations to BIO labels."""
    text = row[f"{split}.SRC"]
    original_tokens = tokenize(text)
    rendered, tags = [], []
    weak_items = 0

    def walk(tree, negated=False):
        nonlocal weak_items
        label, children = tree
        negated = negated or label == "NOT"
        if label in ALIASES:
            if not children or any(not isinstance(child, str) for child in children):
                raise ValueError("nested_entity_slot")
            words = tokenize(" ".join(children))
            field = field_name(label, negated)
            rendered.extend(words)
            tags.extend([f"B-{field}"] + [f"I-{field}"] * (len(words) - 1))
            return
        if label not in {"ORDER", "PIZZAORDER", "DRINKORDER", "NOT", "COMPLEX_TOPPING", "COMPLEX"}:
            raise ValueError(f"unsupported_constructor:{label}")
        for child in children:
            if isinstance(child, tuple):
                qualifier_negation = negated and label in {"COMPLEX", "COMPLEX_TOPPING"} and any(
                    isinstance(nested, tuple) and nested[0] == "QUANTITY" for nested in children
                )
                walk(child, negated and (not qualifier_negation or child[0] == "QUANTITY"))
            else:
                for word in tokenize(child):
                    rendered.append(word)
                    is_item = label == "PIZZAORDER" and normalize(word) in {"pizza", "pizzas", "pie", "pies"}
                    tags.append("B-ITEM" if is_item else "O")
                    weak_items += int(is_item)

    for root in parse_trees(row[f"{split}.TOP"]):
        walk(root)
    if [normalize(word) for word in rendered] != [normalize(word) for word in original_tokens]:
        raise ValueError("top_transcript_mismatch")
    if not original_tokens:
        raise ValueError("empty_example")
    return {"id": example_id, "source": f"pizza/{split}", "text": text,
            "tokens": original_tokens, "tags": tags, "weak_item_heads": weak_items,
            "schema_version": SCHEMA_VERSION}


def sample_pizza(path, limit=10000, seed=42):
    """Sample PIZZA training records."""
    rng = random.Random(seed)
    reservoir = []
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".json") and not name.startswith("__MACOSX/")]
        if len(names) != 1:
            raise ValueError("Expected one JSONL file in the PIZZA training archive")
        with archive.open(names[0]) as handle:
            for index, line in enumerate(handle):
                if index < limit:
                    reservoir.append((index, json.loads(line)))
                else:
                    target = rng.randrange(index + 1)
                    if target < limit:
                        reservoir[target] = (index, json.loads(line))
    return sorted(reservoir)


def read_jsonl(path):
    """Read JSONL records."""
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    """Write JSONL records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def template_key(row):
    """Mask entities to identify wording templates."""
    result = []
    cursor = 0
    for field, start, end in entities(row["tags"]):
        result.extend(normalize(word) for word in row["tokens"][cursor:start])
        result.append(f"<{field}>")
        cursor = end
    result.extend(normalize(word) for word in row["tokens"][cursor:])
    return tuple(result)


def split_templates(rows, fraction=0.15, seed=42):
    """Split examples by wording template."""
    train, validation = [], []
    rng = random.Random(seed)
    groups = sorted({template_key(row) for row in rows})
    if len(groups) < 2:
        raise ValueError("Need at least two wording templates")
    rng.shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    held_out = set(groups[:count])
    for row in rows:
        target = validation if template_key(row) in held_out else train
        target.append(row)
    return train, validation


def prepare(raw_dir="data/raw", output_dir="data/processed", pizza_limit=10000, generated_per_domain=400):
    """Prepare shared training and validation data."""
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    accepted = []
    report, rejected, official_dev = {}, [], []
    for domain in ("burrito", "sub"):
        source = f"foodordering/{domain}/train"
        rows = read_jsonl(raw_dir / "foodordering" / domain / "train.json")
        reasons = Counter()
        for index, row in enumerate(rows):
            try:
                example = convert(row, source, f"{source}/{index}")
                accepted.append(example)
            except ValueError as exc:
                reasons[str(exc)] += 1
                rejected.append({"source": source, "index": index, "reason": str(exc), "row": row})
        report[source] = {"input": len(rows), "accepted": len(rows) - sum(reasons.values()), "rejected": dict(reasons)}
    for domain in ("burrito", "sub", "burger", "coffee"):
        for index, row in enumerate(read_jsonl(raw_dir / "foodordering" / domain / "dev.json")):
            official_dev.append({"id": f"foodordering/{domain}/dev/{index}", "source": f"foodordering/{domain}/dev", **row})

    for split, indexed in (
        ("train", sample_pizza(raw_dir / "pizza" / "PIZZA_train.10_percent.json.zip", pizza_limit)),
        ("dev", enumerate(read_jsonl(raw_dir / "pizza" / "PIZZA_dev.json"))),
    ):
        reasons = Counter()
        pizza_rows = []
        input_count = 0
        for index, row in indexed:
            input_count += 1
            try:
                pizza_rows.append(convert_pizza(row, split, f"pizza/{split}/{index}"))
            except ValueError as exc:
                reasons[str(exc)] += 1
                rejected.append({"source": f"pizza/{split}", "index": index, "reason": str(exc), "row": row})
            if split == "dev":
                official_dev.append({"id": f"pizza/dev/{index}", "source": "pizza/dev", "SRC": row["dev.SRC"], "EXR": row["dev.EXR"]})
        report[f"pizza/{split}"] = {"input": input_count, "accepted": len(pizza_rows), "rejected": dict(reasons)}
        if split == "train":
            accepted.extend(pizza_rows)
        else:
            human_pizza = pizza_rows

    generated = generate(generated_per_domain)
    for row in generated:
        row["schema_version"] = SCHEMA_VERSION
    accepted.extend(generated)
    report["generated_examples"] = {"count": len(generated), "generator_version": GENERATOR_VERSION, "seed": 73, "per_domain": generated_per_domain}


    def key(row):
        return tuple(normalize(token) for token in row["tokens"])

    seen = {tuple(normalize(token) for token in tokenize(row["SRC"])) for row in official_dev}
    unique = []
    for row in accepted:
        identity = key(row)
        if identity not in seen:
            unique.append(row)
            seen.add(identity)
    report["removed_duplicate_transcripts_or_official_dev_overlap"] = len(accepted) - len(unique)
    train, validation = split_templates(unique)
    validation.extend(human_pizza)
    converted = {"train": train, "validation": validation}
    for split, rows in converted.items():
        if not rows:
            raise ValueError(f"No usable {split} examples")
        write_jsonl(output_dir / f"{split}.jsonl", rows)
    (output_dir / "human_pizza_dev.jsonl").unlink(missing_ok=True)
    write_jsonl(output_dir / "rejected.jsonl", rejected)
    write_jsonl(output_dir / "official_dev.jsonl", official_dev)
    report["validation"] = {"type": "combined held-out synthetic templates and human PIZZA development examples", "fraction_of_synthetic_template_groups": 0.15, "seed": 42}
    report["official_dev_preserved_as_canonical_orders"] = len(official_dev)
    report["final_counts"] = {split: len(rows) for split, rows in converted.items()}
    report["raw_sha256"] = {
        str(path.relative_to(raw_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(raw_dir.rglob("*")) if path.is_file() and path.suffix in {".json", ".zip"}
    }
    report["schema_version"] = SCHEMA_VERSION
    report["pizza_sample"] = {"limit": pizza_limit, "seed": 42, "method": "reservoir from upstream 10% archive"}
    report["upstream_revisions"] = {"foodordering": FOOD_REVISION, "pizza": PIZZA_REVISION}
    (output_dir / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "labels.json").write_text(json.dumps(label_map(), indent=2) + "\n", encoding="utf-8")
    manifest = {"schema_version": SCHEMA_VERSION, "preparation": report, "files": {}}
    for filename in ("train.jsonl", "validation.jsonl", "official_dev.jsonl", "labels.json"):
        path = output_dir / filename
        manifest["files"][filename] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if filename.endswith(".jsonl"):
            manifest["files"][filename]["ids"] = [row["id"] for row in read_jsonl(path)]
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return report
