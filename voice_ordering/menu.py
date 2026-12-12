"""Load and match restaurant menus."""

import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from .text import stem, tokenize

NOT_MENTIONED = "not mentioned"
MENU_WORDS = {word: str(n) for n, word in enumerate("one two three four five six seven eight nine ten".split(), 1)}
MENU_WORDS.update({"&": "and", "barbecue": "bbq", "barbeque": "bbq"})


def phrase_key(text):
    """Normalize a menu phrase."""
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return tuple(MENU_WORDS.get(word.lower(), stem(word)) for word in tokenize(text)
                 if word == "&" or any(char.isalnum() for char in word))


FOOD_ALIASES = {phrase_key(name): aliases for name, aliases in {
    "blt": ["bacon sandwich"],
    "classic burger": ["regular burger", "hamburger"],
    "double burger": ["double stack", "two patty burger"],
    "fettuccine alfredo": ["creamy pasta", "alfredo pasta"],
    "fish sandwich": ["fish filet sandwich", "fish fillet sandwich"],
    "buttermilk pancakes": ["stack of pancakes", "pancake stack"],
    "crunchwrap supreme": ["crunch wrap supreme"],
    "cuban sandwich": ["cubano"],
    "avocado toast": ["avo toast"],
    "espresso": ["expresso"],
    "iced caramel macchiato": ["ice caramel macchiato"],
    "kids meal": ["kid's meal", "kid meal"],
    "white pizza": ["pizza bianca", "bianca pizza"],
    "four cheese pizza": ["quattro formaggi", "pizza quattro formaggi"],
    "penne marinara": ["red sauce penne", "marinara pasta"],
    "penne alla vodka": ["vodka pasta", "pink sauce penne"],
    "grilled cheese": ["toasted cheese sandwich", "cheese sandwich"],
    "spaghetti carbonara": ["egg pasta", "bacon pasta"],
    "spaghetti & meatballs": ["spaghetti with meatballs"],
    "veggie pizza": ["garden pizza", "vegetable pizza"],
    "bagel with lox": ["lox bagel"],
}.items()}


def short_aliases(entry):
    """Derive exact shortened food names without dropping dietary exclusions."""
    if "customizations" not in entry:
        return set()
    match = re.fullmatch(r"(.*?)\s*\(([^()]+)\)\s*", entry["name"])
    main = phrase_key(match[1] if match else entry["name"])
    detail = phrase_key(match[2]) if match else ()
    if set(main + detail) & {"no", "not", "without", "free", "vegan", "vegetarian", "decaf"}:
        return set()
    bases = [main, *(main[i:] for i in range(1, len(main) - 1))]
    bases = [base for base in bases if base and base[0] not in {"with", "and", "or", "of", "the", "a", "an", "on", "in"}]
    if len(main) >= 3 and main[-1] in {"breast", "bowl", "plate", "sandwich", "link"}:
        bases.append(main[:-1])
    return {key for base in bases for key in (base, base + detail, detail + base)}


def alias_index(options):
    """Prefer full menu aliases over shortened names."""
    exact, shortened, derived = {}, {}, {}
    for option in options:
        primary = Menu.aliases(option, derived=False)
        for key in primary:
            exact.setdefault(key, {})[option["id"]] = option
        for key in Menu.aliases(option) - primary:
            derived.setdefault(key, {})[option["id"]] = option
        for key in short_aliases(option):
            shortened.setdefault(key, {})[option["id"]] = option
    return {**derived, **shortened, **exact}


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
            required = item.get("required_fields", ["size"] if item["sizes"] else [])
            dimensions = {"size": "sizes", "style": "styles", "container": "containers", "volume": "volumes"}
            if not isinstance(required, list) or any(not isinstance(field, str) or field not in {*dimensions, "quantity"} for field in required):
                raise ValueError("Unsupported required field")
            if any(not item[dimensions[field]] for field in required if field in dimensions):
                raise ValueError("Required dimensions need available choices")
            item["required_fields"] = required
            if not isinstance(item.get("option_groups", []), list):
                raise ValueError("Option groups must be a list")
            item["option_groups"] = entries(item.get("option_groups", []))
            for group in item["option_groups"]:
                if not isinstance(group.get("choices"), list):
                    raise ValueError("Option group choices must be a list")
                group["choices"] = entries(group.get("choices", []))
                if not group["choices"] or not isinstance(group.get("required", False), bool) or not isinstance(group.get("multi_select", False), bool):
                    raise ValueError("Option groups need choices and boolean selection flags")
                for choice in group["choices"]:
                    if choice["name"].lower().startswith("no "):
                        choice["aliases"] = [*choice.get("aliases", []), "without " + choice["name"][3:]]
            choices = [choice for group in item["option_groups"] for choice in group["choices"]]
            for choice in choices:
                prefix, _, name = choice["name"].partition(" ")
                if prefix.lower() == "fresh" and (short := phrase_key(name)):
                    competing = [other for other in choices if other is not choice
                                 and any(alias[-len(short):] == short for alias in self.aliases(other))]
                    if not competing:
                        choice["aliases"] = [*choice.get("aliases", []), name]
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
    def aliases(entry, derived=True):
        """List normalized entry aliases."""
        names = [entry["name"], *entry.get("aliases", [])]
        match = re.fullmatch(r"(.*?)\s*\(([^()]+)\)\s*", entry["name"])
        if match:
            names.append(f"{match[2]} {match[1]}")
        if "customizations" in entry:
            base = match[1] if match else entry["name"]
            words = base.split()
            if len(words) == 2:
                names.append(" ".join(reversed(words)) + (f" {match[2]}" if match else ""))
            if derived:
                for alias in FOOD_ALIASES.get(phrase_key(base), []):
                    names.append(alias)
                    if match:
                        names.extend((f"{alias} {match[2]}", f"{match[2]} {alias}"))
        return {phrase_key(alias) for alias in names}

    @classmethod
    def matches(cls, tokens, options):
        """Match menu phrases while retaining original token positions."""
        positions = [(i, word) for i, token in enumerate(tokens) for word in phrase_key(token)]
        words = tuple(word for _, word in positions)
        index = alias_index(options)
        found = []
        position = 0
        lengths = sorted({len(alias) for alias in index}, reverse=True)
        while position < len(words):
            for length in lengths:
                match = index.get(words[position:position + length])
                if match and position + length <= len(words):
                    if any(any(token in {".", "?", "!", ";"} for token in tokens[positions[cut - 1][0] + 1:positions[cut][0]])
                           for cut in range(position + 1, position + length)):
                        continue
                    separated = any(
                        positions[cut][0] > positions[cut - 1][0] + 1
                        and words[position:cut] in index and words[cut:position + length] in index
                        for cut in range(position + 1, position + length)
                    )
                    if separated:
                        continue
                    found.append({"start": positions[position][0], "end": positions[position + length - 1][0] + 1, "options": list(match.values())})
                    position += length
                    break
            else:
                position += 1
        return found

    @classmethod
    def resolve(cls, text, options):
        """Resolve an exact menu alias."""
        key = phrase_key(text)
        return list(alias_index(options).get(key, {}).values())

    def match_items(self, tokens):
        """Resolve a short dish name when its ordered option corroborates it."""
        found = self.matches(tokens, self.items)
        for cue in range(1, len(tokens) - 1):
            if tokens[cue].lower() != "with" or any(m["start"] < cue <= m["end"] for m in found):
                continue
            head = phrase_key(tokens[cue - 1])
            if len(head) != 1:
                continue
            if any(word.lower() in {"no", "not", "without", "skip", "hold", "remove", "except", "don't",
                                    "allergic", "free", "vegan", "vegetarian"} for word in tokens[:cue - 1]):
                continue
            candidates = [item for item in self.items if any(alias[-1:] == head for alias in self.aliases(item))]
            if len(candidates) != 1:
                continue
            item = candidates[0]
            name = phrase_key(item["name"])
            if len(name) != 2 or name[0] not in {"french", "belgian", "classic", "house"} or name[1:] != head:
                continue
            choices = [choice for group in item["option_groups"] for choice in group["choices"]]
            if any(m["start"] == 0 and len(m["options"]) == 1 for m in self.matches(tokens[cue + 1:], choices)):
                found.append({"start": cue - 1, "end": cue, "options": [item]})
        return sorted(found, key=lambda match: match["start"])

    def suggestions(self, text):
        """Suggest names without selecting them."""
        words = phrase_key(text)
        if not words:
            return []
        joined = " ".join(words)
        scores = []
        for item in self.items:
            if not item.get("available", True):
                continue
            aliases = self.aliases(item) | short_aliases(item)
            score = max((max(SequenceMatcher(None, joined, " ".join(alias)).ratio(),
                             SequenceMatcher(None, "".join(words), "".join(alias)).ratio())
                         for alias in aliases), default=0)
            if score >= 0.66:
                scores.append((score, item["id"]))
        return [identity for _, identity in sorted(scores, key=lambda value: (-value[0], value[1]))[:3]]

    def confirmation_name(self, text):
        """Find a distinct, similarly spelled menu name for a yes/no question."""
        spoken = "".join(phrase_key(text))
        if len(spoken) < 8:
            return None
        scores = {}
        for item in self.items:
            if not item.get("available", True):
                continue
            name = item["name"]
            base = name.split(" (")[0]
            forms = [(phrase_key(name), name), (phrase_key(base), base)]
            forms.extend((alias, base) for alias in self.aliases(item) | short_aliases(item))
            for alias, answer in forms:
                key = "".join(alias)
                if key and key[0] == spoken[0]:
                    scores[answer] = max(scores.get(answer, 0), SequenceMatcher(None, spoken, key).ratio())
        ranked = sorted(scores, key=scores.get, reverse=True)
        if ranked and scores[ranked[0]] >= 0.8 and (len(ranked) == 1 or scores[ranked[0]] - scores[ranked[1]] >= 0.08):
            return ranked[0]
        return None
