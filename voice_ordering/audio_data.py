"""Download a pinned sample of human restaurant-ordering recordings."""

import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

from .data import write_jsonl

REPOSITORY = "doordash/doordash-audio-benchmarks"
REVISION = "390df8065efcb2ab74d798d235cf5c42a5ad08b3"
SHARD_HASHES = (
    "7bf4ef674e65ebd827c82d41ca69f884911b5cb69601fab980b060f1fcbe8e43",
    "c3681dd978c8f22bb3a031f3f72fd3ca0ca9ad9fd84cf9d01baf95b3eecac6f8",
    "59310af70972aaf82f839db1f303aedc82fb42dbb0d5bb04b0550de5a31379fd",
    "5113375db73a36741e9086d353a4800091aec8436286e9c61b9ada995089a9dd",
    "40d64c2d51a432bba68923751aa1ad51f6702ea1c3e5f2866b3002345d009f4e",
    "968787a7091a0a7ae26f6328206c21c72f6ef9afe0288eb0ab52da61f078d3f9",
)


def slug(text):
    """Make a menu identifier."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def project_menu(source, menu_id, required_options=False):
    """Project item names and choices into the local menu schema."""
    items = []
    for category in source["agent_menu"]:
        for entry in category["items"]:
            sizes, customizations, default, groups = [], {}, None, []
            for group in entry.get("option_groups", []):
                if required_options and group["name"].lower() != "size":
                    groups.append({"id": slug(group["name"]), "name": group["name"],
                                   "required": bool(group.get("required")), "multi_select": bool(group.get("multi_select")),
                                   "choices": [{"id": slug(choice["name"]), "name": choice["name"]} for choice in group["choices"]]})
                for choice in group["choices"]:
                    name = choice["name"]
                    if group["name"].lower() == "size":
                        if not choice.get("no_choice"):
                            sizes.append({"id": slug(name), "name": name})
                            if name == group.get("default"):
                                default = slug(name)
                    elif not choice.get("no_choice") and not required_options:
                        customizations.setdefault(slug(name), {"id": slug(name), "name": name})
            items.append({"id": entry["base_id"], "name": entry["name"],
                          "aliases": [entry["base_id"].replace("-", " ")],
                          "sizes": sizes, "default_size": default,
                          "customizations": list(customizations.values())})
            if required_options:
                items[-1]["option_groups"] = groups
                items[-1]["required_fields"] = ["size"] if any(group["name"].lower() == "size" and group.get("required") for group in entry.get("option_groups", [])) else []
    return {"id": menu_id, "items": items}


def expand_training_audio(training, validation, raw, output):
    """Extract additional human turns from downloaded training shards."""
    import pyarrow.parquet as parquet

    raw, output = Path(raw), Path(output).resolve()
    result = list(training)
    seen_ids = {row["id"] for row in training + validation}
    seen_hashes = {row["audio_sha256"] for row in training + validation}
    validation_hashes = {row["audio_sha256"] for row in validation}
    blocked_tasks = {row["task_id"] for row in validation}
    sources = {}
    for shard in range(5):
        path = (raw if shard == 0 else raw / f"shard-{shard}") / f"test-{shard:05d}-of-00006.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing downloaded audio shard: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHARD_HASHES[shard]:
            raise ValueError(f"Audio dataset checksum mismatch: {path}")
        sources[str(path)] = digest
        for task in parquet.read_table(path).to_pylist():
            if task["task_id"] in blocked_tasks:
                continue
            clips = [clip for clip in task["clips"] if clip.get("clip_source") == "manifest"
                     and clip["transcript"].strip() and not clip["clip_kind"].endswith("_post_revision")
                     and not clip.get("timing_unreliable") and 0 < float(clip.get("audio_duration") or 0) <= 30]
            if any(hashlib.sha256(clip["audio"]["bytes"]).hexdigest() in validation_hashes for clip in clips):
                continue
            for clip in clips:
                identity = f"{task['task_id']}__{clip['clip_id']}"
                content = clip["audio"]["bytes"]
                digest = hashlib.sha256(content).hexdigest()
                if identity in seen_ids or digest in seen_hashes:
                    continue
                if not re.fullmatch(r"[a-zA-Z0-9_.-]+", identity):
                    raise ValueError("Unsafe source clip identifier")
                audio = output / "audio" / f"{identity}.wav"
                menu = output / "menus" / f"{task['task_id']}.json"
                audio.parent.mkdir(parents=True, exist_ok=True)
                menu.parent.mkdir(exist_ok=True)
                audio.write_bytes(content)
                if not menu.exists():
                    menu.write_text(json.dumps(project_menu(json.loads(task["menu"]), task["task_id"]), indent=2) + "\n", encoding="utf-8")
                result.append({"id": identity, "audio": str(audio), "menu": str(menu),
                               "text": clip["transcript"], "restaurant": task["restaurant"],
                               "task_id": task["task_id"], "group_id": "task:" + task["task_id"],
                               "clip_kind": clip["clip_kind"], "audio_sha256": digest})
                seen_ids.add(identity)
                seen_hashes.add(digest)
    return result, {"added_examples": len(result) - len(training), "source_sha256": sources,
                    "selection": "Human manifest turns, including corrections and restatements; no post-revision clips, unreliable timing, duplicates or validation tasks. Shard 5 excluded."}


def download_audio(output=None, limit=None, shard=0):
    """Extract human order clips from a pinned shard."""
    import pyarrow.parquet as parquet

    if not 0 <= shard < len(SHARD_HASHES):
        raise ValueError("Audio shard must be between 0 and 5")
    remote_shard = f"data/test-{shard:05d}-of-00006.parquet"
    output = Path(output or ("data/raw/doordash" if shard == 0 else f"data/raw/doordash/shard-{shard}"))
    output.mkdir(parents=True, exist_ok=True)
    for remote in ("LICENSE", "README.md", remote_shard):
        path = output / Path(remote).name
        if not path.exists():
            url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{remote}?download=true"
            with urlopen(url, timeout=90) as response:
                content = response.read()
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
        if remote == remote_shard and hashlib.sha256(path.read_bytes()).hexdigest() != SHARD_HASHES[shard]:
            raise ValueError(f"Audio dataset checksum mismatch: {path}")
    rows = []
    for task in parquet.read_table(output / Path(remote_shard).name).to_pylist():
        selected = [clip for clip in task["clips"] if clip["clip_kind"] == "main"
                    and clip["clip_source"] == "manifest" and clip["transcript"].strip()]
        for clip in selected:
            if limit is not None and len(rows) >= limit:
                break
            identity = f"{task['task_id']}__{clip['clip_id']}"
            if not re.fullmatch(r"[a-zA-Z0-9_.-]+", identity):
                raise ValueError("Unsafe source clip identifier")
            audio = Path("audio") / f"{identity}.wav"
            menu = Path("menus") / f"{task['task_id']}.json"
            (output / audio).parent.mkdir(exist_ok=True)
            (output / menu).parent.mkdir(exist_ok=True)
            content = clip["audio"]["bytes"]
            (output / audio).write_bytes(content)
            projected = project_menu(json.loads(task["menu"]), task["task_id"])
            (output / menu).write_text(json.dumps(projected, indent=2) + "\n", encoding="utf-8")
            rows.append({"id": identity, "audio": str(audio), "menu": str(menu),
                         "text": clip["transcript"], "restaurant": task["restaurant"],
                         "task_id": task["task_id"], "clip_kind": clip["clip_kind"],
                         "audio_sha256": hashlib.sha256(content).hexdigest()})
    if not rows:
        raise ValueError("No human order recordings found")
    write_jsonl(output / "manifest.jsonl", rows)
    attribution = {
        "source": f"https://huggingface.co/datasets/{REPOSITORY}", "revision": REVISION,
        "citation": "DoorDash, Inc. (2026). DoorDash-Audio-Benchmarks.",
        "license": "LicenseRef-DoorDash-Audio-Benchmarks-Dataset-License-1.0; see LICENSE",
        "selection": f"All human main/manifest clips in shard {shard}, in source order; optional prefix limit",
        "examples": len(rows), "shard": shard, "shard_sha256": SHARD_HASHES[shard],
        "modifications": "Audio and transcripts unchanged; clips extracted, menus projected into local schema",
        "scope": "Single-turn audio checks; not the official multi-turn benchmark. Menu projections omit dialogue rules, required option groups, and implicit defaults.",
    }
    (output / "source.json").write_text(json.dumps(attribution, indent=2) + "\n", encoding="utf-8")
    return {"examples": len(rows), "manifest": str(output / "manifest.jsonl"), "source": attribution["source"]}
