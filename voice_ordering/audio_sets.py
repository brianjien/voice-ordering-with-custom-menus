"""Prepare menu-matched audio evaluation cohorts."""

import hashlib
import json
import os
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from urllib.request import urlopen

from .data import read_jsonl, write_jsonl
from .menu import Menu, phrase_key

AIC_REPO = "ai-coustics/aic_drive_thru_intercom_en"
AIC_REVISION = "c6e3b495c0a0394fdd715ea2f444622dac6bc319"
AIC_SHA256 = "9c03ef17b438ae38653578fda6585b4e1e6f7df32f70860d3882566a61ae7cab"
SCOPE_RULES = {
    "pizza": r"pizza|calzone",
    "burgers": r"burger|cheeseburger|hamburger|whopper|big mac|mcnuggets?",
    "tacos": r"tacos?|burritos?|quesadilla|enchilada|crunchwrap|nachos|carnitas|pastor",
    "sandwiches": r"sandwich|panini|reuben|cheesesteak|blt|sub|wrap|tuna melt",
    "breakfast": r"breakfast|pancakes?|waffles?|omelette|omelet|eggs?|mcmuffin|bagel|toast|hash browns?",
    "coffee": r"coffee|latte|macchiato|cappuccino|espresso|americano|mocha",
    "drinks": r"coke|cola|soda|lemonade|tea|water|smoothie|juice|milkshake|lassi",
    "salads": r"salads?|coleslaw",
    "indian": r"indian|biryani|vindaloo|paneer|tikka|tandoori|naan|samosa|butter chicken|aloo|dal|gulab jamun",
    "italian": r"italian|pasta|spaghetti|lasagna|linguine|fettuccine|penne|ravioli|tortellini|gnocchi|ziti|parmesan|bruschetta|tiramisu|cannoli",
    "asian": r"asian|chinese|thai|japanese|sushi|curry|noodles?|pad thai|tom yum|satay|fried rice|orange chicken|gyoza|edamame|miso|nigiri|sashimi|rolls?",
    "grill": r"barbecue|bbq|brisket|ribs?|wings?|chicken|fish|salmon|shrimp|lobster|crab|calamari|chowder|pulled pork|burnt ends|smoked sausage",
    "sides": r"fries|chips|nuggets?|vegetables?|beans|cornbread|kids? meal|kid's meal",
    "desserts": r"dessert|pie|cake|cheesecake|churros?|sundae|gelato|sorbet|panna cotta|creme brulee",
}
BRANDS = {"mcdonalds": r"mcdonald'?s?|mcd|big mac|mcmuffins?|mcnuggets?|mcchicken|mccrispy|happy meal",
          "burger_king": r"burger king|whoppers?", "dominos": r"domino'?s?",
          "taco_bell": r"taco bell|crunchwrap|cheesy roll up"}
REVIEWED_INTERCOM = {
    "aic_c4ec20f6": ("tacos", ("crunchwrap_supreme",)),
    "aic_a436f4dd": ("tacos", ("fries",)),
    "aic_a6c51cc8": ("tacos", ()),
    "aic_dfac9722": ("burgers", ("fries",)),
    "aic_c93d3239": ("coffee", ("latte", "americano")),
}


def matches(text, pattern):
    """Match whole food or restaurant phrases."""
    return bool(re.search(r"\b(?:" + pattern + r")\b", text.lower()))


def named_menu_item(text, menu, item_ids=None):
    """Find a listed item or explicit alias in a reference transcript."""
    words = phrase_key(text)
    for item in menu.items:
        if item_ids is not None and item["id"] not in item_ids:
            continue
        for name in (item["name"], *item.get("aliases", [])):
            key = phrase_key(name)
            if key and any(words[start:start + len(key)] == key for start in range(len(words) - len(key) + 1)):
                return True
    return False


def paired_menu_match(row, task, menu):
    """Check source item evidence against the paired restaurant menu."""
    node_id = row["id"].removeprefix(row["task_id"] + "__")
    node = json.loads(task["decision_tree"])["nodes"].get(node_id, {})
    intended = node.get("covered_item_names") or ([node["item_name"]] if node.get("item_name") else [])
    offered = {phrase_key(item["name"].split(" (")[0]) for item in menu.items}
    offered.update(phrase_key(item["name"]) for item in menu.items)
    if not intended or any(phrase_key(name) not in offered for name in intended):
        return False
    if named_menu_item(row["text"], menu):
        return True
    words = phrase_key(row["text"])
    aliases = node.get("covered_item_aliases") or [node.get("item_verbal_variants") or []]
    variants = [name for names in aliases for name in names]
    for name in [*intended, *variants]:
        key = phrase_key(name)
        if not key:
            continue
        for width in range(max(1, len(key) - 1), len(key) + 2):
            for start in range(len(words) - width + 1):
                if SequenceMatcher(None, " ".join(key), " ".join(words[start:start + width])).ratio() >= 0.84:
                    return True
    return False


def download_intercom(output="data/raw/aic_drive_thru"):
    """Extract the pinned human drive-through evaluation recordings."""
    import pyarrow.parquet as parquet

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("README.md", "eval.parquet"):
        path = output / filename
        if not path.exists():
            url = f"https://huggingface.co/datasets/{AIC_REPO}/resolve/{AIC_REVISION}/{filename}?download=true"
            with urlopen(url, timeout=90) as response:
                content = response.read()
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
    if hashlib.sha256((output / "eval.parquet").read_bytes()).hexdigest() != AIC_SHA256:
        raise ValueError("Intercom dataset checksum mismatch")
    rows = []
    for entry in parquet.read_table(output / "eval.parquet").to_pylist():
        identity = "aic_" + entry["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", identity):
            raise ValueError("Unsafe recording ID")
        audio = Path("audio") / (identity + ".wav")
        (output / audio).parent.mkdir(exist_ok=True)
        content = entry["mix"]["bytes"]
        (output / audio).write_bytes(content)
        rows.append({"id": identity, "audio": str(audio), "text": entry["transcript"],
                     "speaker_id": entry["speaker_id"], "menu_type": entry["menu_type"],
                     "source": AIC_REPO, "audio_sha256": hashlib.sha256(content).hexdigest()})
    write_jsonl(output / "manifest.jsonl", rows)
    source = {"source": f"https://huggingface.co/datasets/{AIC_REPO}", "revision": AIC_REVISION,
              "parquet_sha256": AIC_SHA256, "examples": len(rows), "license": "CC-BY-NC-4.0",
              "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
              "attribution": "ai-coustics, aic_drive_thru_intercom_en",
              "modifications": "Extracted original mix audio; transcripts unchanged; no selection in source manifest",
              "use": "External academic evaluation; not training"}
    (output / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    return source


def prepare_tests(manifests, output, menus="menus", exclude=()):
    """Select menu-matched recordings and audit every exclusion."""
    menus, output = Path(menus).resolve(), Path(output)
    blocked_tasks, blocked_audio = set(), set()
    for path in exclude:
        for row in read_jsonl(path):
            if row.get("task_id"):
                blocked_tasks.add(row["task_id"])
            audio = Path(path).resolve().parent / row["audio"]
            blocked_audio.add(hashlib.sha256(audio.read_bytes()).hexdigest())
    selected, review, audit, seen_ids, seen_audio = [], [], [], set(), set()
    for path in manifests:
        path = Path(path).resolve()
        source_tasks = {}
        parquets = list(path.parent.glob("test-*-of-00006.parquet"))
        if parquets:
            import pyarrow.parquet as parquet
            source_tasks = {task["task_id"]: task for task in parquet.read_table(
                parquets[0], columns=["task_id", "menu", "decision_tree"]).to_pylist()}
        for original in read_jsonl(path):
            row = dict(original)
            audio = path.parent / row["audio"]
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            if row.get("audio_sha256", digest) != digest:
                raise ValueError(f"Audio checksum mismatch: {audio}")
            categories = [name for name, pattern in SCOPE_RULES.items() if matches(row["text"], pattern)]
            metadata_category = {"burger": "burgers", "taco": "tacos", "sandwich": "sandwiches"}.get(row.get("menu_type"), row.get("menu_type"))
            source_menu = path.parent / row["menu"] if row.get("menu") else None
            menu_categories = []
            if source_menu:
                names = " ".join(item["name"] for item in Menu.load(source_menu).items)
                menu_categories = [name for name, pattern in SCOPE_RULES.items() if matches(names, pattern)]
            brands = [name for name, pattern in BRANDS.items() if matches(row.get("restaurant", "") + " " + row["text"], pattern)]
            source_brands = [name for name, pattern in BRANDS.items() if matches(row.get("restaurant", ""), pattern)]
            reason = "verified menu match"
            if row.get("task_id") in blocked_tasks or digest in blocked_audio:
                reason = "training or validation overlap"
            elif row["id"] in seen_ids or digest in seen_audio:
                reason = "duplicate"
            elif not categories and not brands and metadata_category not in SCOPE_RULES and not menu_categories:
                reason = "review: no supported food or restaurant evidence"
            record = {"id": row["id"], "source_manifest": str(path), "categories": categories,
                      "metadata_category": metadata_category, "source_menu_categories": menu_categories,
                      "brand_cues": brands, "audio_sha256": digest}
            if reason == "verified menu match":
                if source_menu:
                    menu, assignment = source_menu, "original paired restaurant menu"
                    if row.get("task_id") in source_tasks:
                        if not paired_menu_match(row, source_tasks[row["task_id"]], Menu.load(menu)):
                            reason = "no verified item on paired restaurant menu"
                        else:
                            from .audio_data import project_menu
                            task_id = row["task_id"]
                            if not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
                                raise ValueError("Unsafe task ID")
                            menu = output.resolve().parent / (output.stem + "_menus") / (task_id + ".json")
                            menu.parent.mkdir(parents=True, exist_ok=True)
                            menu.write_text(json.dumps(project_menu(json.loads(source_tasks[task_id]["menu"]), task_id, required_options=True), indent=2) + "\n")
                            assignment = "original restaurant menu with required option groups preserved"
                    elif not named_menu_item(row["text"], Menu.load(menu)):
                        reason = "no named item on supplied restaurant menu"
                else:
                    profile = source_brands[0] if len(source_brands) == 1 else metadata_category if metadata_category in SCOPE_RULES else None
                    menu = menus / (str(profile) + ".json")
                    assignment = "sample brand menu from source restaurant metadata" if source_brands else "reviewed sample food-category menu"
                    if profile is None or not menu.is_file():
                        reason = "no verified restaurant menu"
                    elif row.get("source") == AIC_REPO:
                        reviewed = REVIEWED_INTERCOM.get(row["id"])
                        active_menu = Menu.load(menu)
                        if (not reviewed or reviewed[0] != profile
                                or any(key not in active_menu.by_id or not named_menu_item(row["text"], active_menu, {key})
                                       for key in reviewed[1])
                                or not reviewed[1] and not matches(row["text"], SCOPE_RULES[profile])):
                            reason = "no verified match to assigned sample menu"
                        else:
                            record["reviewed_menu_item_ids"] = list(reviewed[1])
                    elif not source_brands or any(brand != profile for brand in brands) or not named_menu_item(row["text"], Menu.load(menu)):
                        reason = "no verified match to named restaurant menu"
                record.update(menu=str(menu), assignment=assignment)
            record["reason"] = reason
            if reason == "verified menu match":
                selected.append({**row, "audio": str(audio), "audio_sha256": digest, "menu": str(menu),
                                 "menu_hints": True, "selection": record})
                seen_ids.add(row["id"])
                seen_audio.add(digest)
            else:
                review.append({**row, "audio": str(audio), "selection": record})
            audit.append(record)
    if not selected:
        raise ValueError("No in-scope recordings; inspect the source food categories")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, selected)
    write_jsonl(output.with_suffix(".review.jsonl"), review)
    summary = {"policy": "verified-menu-v2", "selection": "Paired source restaurant menus or manually reviewed intercom menu assignments; reference transcripts and source metadata only",
               "source_examples": len(audit), "selected": len(selected), "review_or_excluded": len(review),
               "reasons": dict(Counter(row["reason"] for row in audit)),
               "categories": dict(Counter(name for row in audit if row["reason"] == "verified menu match" for name in row["categories"])),
               "excluded_manifests": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in exclude},
               "source_manifests": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in manifests},
               "manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
               "menu_sha256": {row["menu"]: hashlib.sha256(Path(row["menu"]).read_bytes()).hexdigest() for row in selected},
               "audit": audit}
    output.with_suffix(".selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {key: value for key, value in summary.items() if key not in {"audit", "menu_sha256"}}


def prepare_splits(raw="data/raw/doordash", output="data/processed/restaurant_audio", seed=42):
    """Build menu-matched task splits and freeze the prospective test manifest."""
    from .audio_data import SHARD_HASHES

    raw, output = Path(raw), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Audio split directory already contains files: {output}")
    manifests = []
    for shard, expected in enumerate(SHARD_HASHES):
        folder = raw if shard == 0 else raw / f"shard-{shard}"
        parquet = folder / f"test-{shard:05d}-of-00006.parquet"
        if hashlib.sha256(parquet.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source shard checksum mismatch: {parquet}")
        manifests.append(folder / "manifest.jsonl")
    output.mkdir(parents=True, exist_ok=True)
    selection = prepare_tests(manifests, output / "cohort.jsonl")
    rows = read_jsonl(output / "cohort.jsonl")
    groups = {}
    for row in rows:
        groups.setdefault(row["task_id"], []).append(row)
    if len({row["audio_sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate audio in menu-matched cohort")
    candidates = {}
    for task, clips in groups.items():
        shards = {int(re.search(r"shard-(\d+)", clip["selection"]["source_manifest"]).group(1))
                  if "shard-" in clip["selection"]["source_manifest"] else 0 for clip in clips}
        if shards <= {3, 4}:
            candidates[task] = clips
    if len(candidates) < 2:
        raise ValueError("Not enough previously unevaluated tasks to reserve validation and test")
    by_restaurant = {}
    for task, clips in candidates.items():
        by_restaurant.setdefault(clips[0]["restaurant"], []).append(task)
    rng = random.Random(seed)
    heldout = {"validation": set(), "test": set()}
    counts = {"validation": 0, "test": 0}
    for restaurant in sorted(by_restaurant):
        tasks = sorted(by_restaurant[restaurant])
        rng.shuffle(tasks)
        for task in tasks:
            destination = min(counts, key=lambda name: counts[name])
            heldout[destination].add(task)
            counts[destination] += len(candidates[task])
    splits = {"train": [], "validation": [], "test": []}
    for row in rows:
        task = row["task_id"]
        name = "test" if task in heldout["test"] else "validation" if task in heldout["validation"] else "train"
        splits[name].append({key: row[key] for key in ("id", "text", "restaurant", "task_id", "clip_kind", "audio_sha256", "menu_hints")}
                            | {"audio": os.path.relpath(row["audio"], output.resolve()),
                               "menu": os.path.relpath(row["menu"], output.resolve()),
                               "group_id": "task:" + task})
    if not all(splits.values()):
        raise ValueError("An audio split is empty")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        for key in ("id", "task_id", "audio_sha256", "group_id"):
            if {row[key] for row in splits[left]} & {row[key] for row in splits[right]}:
                raise ValueError(f"{left}/{right} overlap: {key}")
    for name, clips in splits.items():
        write_jsonl(output / f"{name}.jsonl", clips)
    source = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in manifests}
    report = {
        "source": "https://huggingface.co/datasets/doordash/doordash-audio-benchmarks",
        "source_revision": "390df8065efcb2ab74d798d235cf5c42a5ad08b3",
        "seed": seed,
        "selection": {key: selection[key] for key in ("source_examples", "selected", "review_or_excluded", "reasons")},
        "splits": {name: {"clips": len(clips), "tasks": len({row["task_id"] for row in clips}),
                          "sha256": hashlib.sha256((output / f"{name}.jsonl").read_bytes()).hexdigest()}
                   for name, clips in splits.items()},
        "source_manifests": source,
        "split_unit": "DoorDash ordering task; no speaker identifiers are published",
        "test_policy": "No test evaluation until the validation configuration is fixed; use --final-test explicitly",
        "historical_exposure": "The retained Whisper v3/v4 checkpoints trained on shards 0-4, including reserved validation/test tasks. They are ineligible for an unbiased final test. The current pretrained turbo+CRF pipeline has not evaluated main-order clips from reserved shards 3-4, but its parser was developed on other DoorDash tasks.",
    }
    (output / "split.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
