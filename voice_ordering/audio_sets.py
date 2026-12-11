"""Prepare food-domain audio evaluation cohorts."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from .data import read_jsonl, write_jsonl
from .menu import Menu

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


def matches(text, pattern):
    """Match whole food or restaurant phrases."""
    return bool(re.search(r"\b(?:" + pattern + r")\b", text.lower()))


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
    """Select by food domain and audit every assignment and exclusion."""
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
            source_tasks = {task["task_id"]: task for task in parquet.read_table(parquets[0], columns=["task_id", "menu"]).to_pylist()}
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
            reason = "food domain"
            if row.get("task_id") in blocked_tasks or digest in blocked_audio:
                reason = "training or validation overlap"
            elif row["id"] in seen_ids or digest in seen_audio:
                reason = "duplicate"
            elif not categories and not brands and metadata_category not in SCOPE_RULES and not menu_categories:
                reason = "review: no supported food or restaurant evidence"
            record = {"id": row["id"], "source_manifest": str(path), "categories": categories,
                      "metadata_category": metadata_category, "source_menu_categories": menu_categories,
                      "brand_cues": brands, "reason": reason, "audio_sha256": digest}
            if reason != "food domain":
                review.append({**row, "audio": str(audio), "selection": record})
            else:
                if source_menu:
                    menu, assignment = source_menu, "original paired restaurant menu"
                    if row.get("task_id") in source_tasks:
                        from .audio_data import project_menu
                        task_id = row["task_id"]
                        if not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
                            raise ValueError("Unsafe task ID")
                        menu = output.resolve().parent / (output.stem + "_menus") / (task_id + ".json")
                        menu.parent.mkdir(parents=True, exist_ok=True)
                        menu.write_text(json.dumps(project_menu(json.loads(source_tasks[task_id]["menu"]), task_id, required_options=True), indent=2) + "\n")
                        assignment = "original restaurant menu with required option groups preserved"
                else:
                    profile = source_brands[0] if len(source_brands) == 1 else metadata_category if metadata_category in SCOPE_RULES else brands[0] if len(brands) == 1 else categories[0] if categories else None
                    menu = menus / (str(profile) + ".json")
                    assignment = "sample brand menu from source restaurant metadata" if source_brands else "sample food-category menu from source metadata" if metadata_category in SCOPE_RULES else "sample menu inferred from reference; recognition hints disabled"
                Menu.load(menu)
                record.update(menu=str(menu), assignment=assignment)
                selected.append({**row, "audio": str(audio), "audio_sha256": digest, "menu": str(menu),
                                 "menu_hints": "inferred from reference" not in assignment, "selection": record})
                seen_ids.add(row["id"])
                seen_audio.add(digest)
            audit.append(record)
    if not selected:
        raise ValueError("No in-scope recordings; inspect the source food categories")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, selected)
    write_jsonl(output.with_suffix(".review.jsonl"), review)
    summary = {"policy": "food-domain-v1", "selection": "Reference food/restaurant cues and source metadata only; no ASR outputs, parser scores, or vocabulary coverage filter",
               "source_examples": len(audit), "selected": len(selected), "review_or_excluded": len(review),
               "reasons": dict(Counter(row["reason"] for row in audit)),
               "categories": dict(Counter(name for row in audit if row["reason"] == "food domain" for name in row["categories"])),
               "excluded_manifests": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in exclude},
               "source_manifests": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in manifests},
               "manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
               "menu_sha256": {row["menu"]: hashlib.sha256(Path(row["menu"]).read_bytes()).hexdigest() for row in selected},
               "audit": audit}
    output.with_suffix(".selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {key: value for key, value in summary.items() if key not in {"audit", "menu_sha256"}}
