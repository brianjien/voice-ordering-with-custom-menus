"""Load and match restaurant menus."""

import json
from difflib import get_close_matches
from pathlib import Path

from .text import stem, tokenize


def phrase_key(text):
    """Normalize a menu phrase."""
    return tuple(stem(word) for word in tokenize(text))


def entries(values):
    """Expand compact menu options."""
    result = []
    for value in values:
        if not isinstance(value, (str, dict)):
            raise ValueError("Menu entries must be strings or objects")
        entry = {"id": value, "name": value} if isinstance(value, str) else dict(value)
        if not isinstance(entry.get("id"), str) or not entry["id"].strip():
            raise ValueError("Menu entries need nonempty string IDs")
        entry.setdefault("name", entry["id"].replace("_", " "))
        if not isinstance(entry["name"], str) or not entry["name"].strip():
            raise ValueError("Menu entries need nonempty names")
        aliases = entry.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(alias, str) or not phrase_key(alias) for alias in aliases):
            raise ValueError("Menu aliases must be nonempty strings")
        if not isinstance(entry.get("available", True), bool):
            raise ValueError("Menu availability must be boolean")
        result.append(entry)
    if len({entry["id"] for entry in result}) != len(result):
        raise ValueError("Menu entry IDs must be unique")
    return result


class Menu:
    """Index menu names and options."""

    def __init__(self, data):
        """Validate and index a menu."""
        if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"].strip():
            raise ValueError("A menu needs a string ID")
        if not isinstance(data.get("items"), list) or not data["items"]:
            raise ValueError("A menu needs an item list")
        self.id = data["id"]
        self.items = entries(data["items"])
        self.by_id = {item["id"]: item for item in self.items}
        for item in self.items:
            for field in ("sizes", "customizations", "styles", "containers", "volumes"):
                if not isinstance(item.get(field, []), list):
                    raise ValueError(f"{field} must be a list")
                item[field] = entries(item.get(field, []))
            if item.get("default_size") is not None and item["default_size"] not in {size["id"] for size in item["sizes"]}:
                raise ValueError("Default size must be a listed size")
            for option in item["customizations"]:
                option.setdefault("actions", ["add", "remove"])
                option.setdefault("amounts", ["regular"])
                if not isinstance(option["actions"], list) or not option["actions"] or any(action not in {"add", "remove"} for action in option["actions"]):
                    raise ValueError("Customization actions must be add/remove")
                if not isinstance(option["amounts"], list) or not option["amounts"] or any(amount not in {"regular", "extra", "light"} for amount in option["amounts"]):
                    raise ValueError("Customization amounts must be regular/extra/light")

    @classmethod
    def load(cls, path):
        """Read a menu JSON file."""
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def aliases(entry):
        """List normalized entry aliases."""
        return {phrase_key(alias) for alias in [entry["name"], *entry.get("aliases", [])]}

    @classmethod
    def matches(cls, tokens, options):
        """Find longest exact menu phrases."""
        words = tuple(stem(token) for token in tokens)
        index = {}
        for option in options:
            for alias in cls.aliases(option):
                index.setdefault(alias, {})[option["id"]] = option
        found = []
        position = 0
        lengths = sorted({len(alias) for alias in index}, reverse=True)
        while position < len(words):
            for length in lengths:
                match = index.get(words[position:position + length])
                if match and position + length <= len(words):
                    found.append({"start": position, "end": position + length, "options": list(match.values())})
                    position += length
                    break
            else:
                position += 1
        return found

    @classmethod
    def resolve(cls, text, options):
        """Resolve an exact menu alias."""
        key = phrase_key(text)
        return [option for option in options if key in cls.aliases(option)]

    def suggestions(self, text):
        """Suggest names without selecting them."""
        names = {" ".join(alias): item["id"] for item in self.items for alias in self.aliases(item)}
        return sorted({names[name] for name in get_close_matches(" ".join(phrase_key(text)), names, n=3, cutoff=0.65)})
