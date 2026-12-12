"""Group word labels into menu orders."""

import re

from .menu import Menu, NOT_MENTIONED, phrase_key
from .conversation import prepare_turn
from .schema import LABELS
from .text import entities, normalize, tokenize

UNITS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
COUNT_WORDS = set(UNITS) | set(TENS) | {"a", "an", "another", "couple", "dozen"}
VAGUE_COUNTS = ("some", "a few", "several", "a lot of", "as many", "all")
SERVING_NOTES = [
    {"id": "dine_in", "name": "for here"},
    {"id": "takeout", "name": "to go", "aliases": ["for takeout", "for takeaway"]},
    {"id": "separate_bags", "name": "in separate bags", "aliases": ["bag them separately"]},
    {"id": "cut_in_half", "name": "cut in half", "aliases": ["cut it in half"]},
]
FOOD_NOTE_ISSUES = {
    "unknown_item", "ambiguous_item", "missing_variant", "unavailable_item",
    "unsupported_size", "unsupported_style", "unsupported_excluded_styles", "unsupported_container",
    "unsupported_volume", "unsupported_customization", "unsupported_amount", "unsupported_action",
    "unavailable_customization", "unavailable_option", "conflicting_option",
}
AMOUNTS = [
    {"id": "extra", "name": "extra", "aliases": ["double", "more", "a bit more", "a lot", "a lot of", "lots of", "go heavy on the"]},
    {"id": "light", "name": "light", "aliases": ["a little", "a little bit", "a little bit of", "very little", "less", "easy on", "not many"]},
    {"id": "regular", "name": "regular", "aliases": ["normal"]},
]
NEGATIVE = {"no", "not", "without", "hold", "avoid", "skip", "remove", "except", "don't", "dont"}
POSITIVE = {"with", "add", "include", "plus", "but"}
FILLER = set("i i'd i'll would like want need please can could you get give me have order ordering for my the a an and or also then with without no not hold avoid skip remove except add include plus but of on top it make that comes come along as well x times quantity any thanks thank to try prefer wanted put in place do don't dont sure absolutely definitely okay ok yeah yep so wait right".split())
FILLER.update("may will we we're we'll gonna sir hi hello alright howdy there those".split())
FILLER.update({"let", "let's", "lets", "just", "gotta", "yes", "well", "oh", "en", "his"})
FILLER.update({"i'm", "we're"})
DIMENSIONS = {"SIZE": "sizes", "STYLE": "styles", "CONTAINER": "containers", "VOLUME": "volumes", "TOPPING": "customizations"}
NAMED_SIZE = (r"(?:size )?(?P<size>extra large|small|medium|large) (?:for|of) (?:the |my )?"
              r"(?P<item>[\w'-]+(?: [\w'-]+)*?)(?: please)?[ .!?]*")
REPAIRS = {
    "reset": ("start over", "start again", "restart the order", "redo the order", "forget everything", "cancel everything", "cancel the order"),
    "undo": ("scratch that", "forget that", "never mind", "nevermind"),
    "cancel": ("cancel", "drop"),
    "change": ("no make it", "no make that", "no i mean", "make it", "make that", "i mean", "actually", "sorry", "instead", "rather", "change"),
}


def clean_speech(tokens, tags):
    """Remove hesitations and repeated starts."""
    pauses = {i for i, word in enumerate(tokens) if re.fullmatch(r"u+h+m*|u+m+|a+h+|e+r+m*|h+m+", normalize(word))}
    for i in range(len(tokens) - 1):
        if [normalize(word) for word in tokens[i:i + 2]] == ["you", "know"]:
            pauses.update((i, i + 1))
        if i + 2 < len(tokens) and tokens[i + 1] == "-" and tokens[i].isalpha() and normalize(tokens[i + 2]).startswith(normalize(tokens[i])):
            pauses.update((i, i + 1))
    rows = [(word, tag) for i, (word, tag) in enumerate(zip(tokens, tags))
            if i not in pauses and not (word == "," and ({i - 1, i + 1} & pauses))]
    cleaned = []
    for index, (word, tag) in enumerate(rows):
        key = normalize(word)
        following = normalize(rows[index + 1][0]) if index + 1 < len(rows) else ""
        if key in {"a", "an"} and (following.isdigit() or following in UNITS | TENS):
            continue
        if following == key and (key in COUNT_WORDS | FILLER or tag == "O"):
            continue
        cleaned.append((word, tag))
    return [word for word, _ in cleaned], [tag for _, tag in cleaned]


def repair_end(words, start, phrase):
    """Match a correction across transcript punctuation."""
    if words[start] != phrase[0]:
        return None
    position = start
    for word in phrase:
        while position < len(words) and words[position] in {",", ".", ";", ":", "-", "—"}:
            position += 1
        if position == len(words) or words[position] != word:
            return None
        position += 1
    return position


def revise_details(tokens, tags, anchor, fragment, fragment_tags, first, replaced):
    """Replace fields on one menu item."""
    item = anchor["options"][0]
    labeled = [span(tokens, field, begin, end) for field, begin, end in entities(tags)]
    incoming = [span(fragment, field, begin, end) for field, begin, end in entities(fragment_tags)]
    old = details(tokens, labeled, 0, len(tokens), anchor, item)
    changes = details(fragment, incoming, 0, len(fragment), first or {"start": -1, "end": -1}, item)
    for group in item.get("option_groups", []):
        field = "OPTION:" + group["id"]
        before = [entry for entry in old if entry["field"] == field]
        after = [entry for entry in changes if entry["field"] == field]
        if group.get("multi_select") or len(before) != 1 or len(after) != 1:
            continue
        prior, new = before[0], after[0]
        outside = fragment[:new["start"]] + fragment[new["end"]:]
        if any(word.lower() != "please" and any(c.isalnum() for c in word) for word in outside):
            continue
        if context(tokens, 0, prior["start"], [])[0]:
            continue
        return (tokens[:prior["start"]] + fragment[new["start"]:new["end"]] + tokens[prior["end"]:],
                tags[:prior["start"]] + fragment_tags[new["start"]:new["end"]] + tags[prior["end"]:], [])
    toppings = [entry for entry in old if entry["field"].removeprefix("NOT_") == "TOPPING"]
    problems = []
    if any(entry["field"].removeprefix("NOT_") == "MODIFIER" for entry in changes) and not any(entry["field"].removeprefix("NOT_") == "TOPPING" for entry in changes):
        if len(toppings) != 1:
            return tokens, tags, [{"code": "ambiguous_correction"}]
        previous = toppings[0]
        fragment += tokens[previous["start"]:previous["end"]]
        fragment_tags += tags[previous["start"]:previous["end"]]
        incoming = [span(fragment, field, begin, end) for field, begin, end in entities(fragment_tags)]
        changes = details(fragment, incoming, 0, len(fragment), first or {"start": -1, "end": -1}, item)
    remove = set()
    for entry in changes:
        field = entry["field"].removeprefix("NOT_")
        prior = [previous for previous in old if previous["field"].removeprefix("NOT_") == field]
        if field == "NUMBER":
            remove.update(vague_count_positions(tokens, 0, anchor["start"]))
        if field == "TOPPING":
            current = Menu.resolve(entry["text"], item["customizations"])
            prior = [previous for previous in prior if Menu.resolve(previous["text"], item["customizations"]) == current or any(option["id"] in replaced for option in Menu.resolve(previous["text"], item["customizations"]))]
            if not prior and toppings and not any(normalize(word) in NEGATIVE | POSITIVE for word in fragment[:entry["start"]]):
                if len(toppings) != 1:
                    problems.append({"code": "ambiguous_correction"})
                else:
                    prior = toppings
        for previous in prior:
            begin = previous["start"]
            if field == "STYLE":
                while begin and normalize(tokens[begin - 1]) in NEGATIVE:
                    begin -= 1
            if field == "TOPPING":
                begin = max([0, anchor["end"], *(other["end"] for other in old if other["end"] <= begin and other["field"] not in {"MODIFIER", "NOT_MODIFIER"})])
            remove.update(range(begin, previous["end"]))
    count = {i for entry in changes if entry["field"] == "NUMBER" for i in range(entry["start"], entry["end"])}
    skip = set(range(first["start"], first["end"])) if first else set()
    rest = [i for i in range(len(fragment)) if i not in skip | count]
    kept = [i for i in range(len(tokens)) if i not in remove]
    if not changes:
        problems.append({"code": "incomplete_correction"})
    return ([fragment[i] for i in sorted(count)] + [tokens[i] for i in kept] + [fragment[i] for i in rest],
            [fragment_tags[i] for i in sorted(count)] + [tags[i] for i in kept] + [fragment_tags[i] for i in rest], problems)


def repair_utterance(tokens, tags, menu):
    """Apply clear revisions within one utterance."""
    tokens, tags = clean_speech(tokens, tags)
    for index in range(len(tokens) - 4, -1, -1):
        if (tokens[index + 1] == "," and normalize(tokens[index]) == normalize(tokens[index + 2])
                and any(match["start"] == 0 and match["end"] >= 2
                        for match in Menu.matches(tokens[index + 2:], menu.items))):
            tokens, tags = tokens[:index] + tokens[index + 2:], tags[:index] + tags[index + 2:]
    spoken = " ".join(map(normalize, tokens))
    replacement = re.search(
        r"\b(?:(?:actually|sorry)\s+[,.]?\s*)?instead of (?:the |a |an )?"
        r"(?P<item>[\w' -]+?)[ ,.!?]+(?=(?:(?:can|could|may) (?:i|we) (?:please )?(?:get|have)|"
        r"(?:i|we)(?:'d| would|'ll)? (?:like|want|have|get))\b)", spoken)
    if replacement:
        start = len(spoken[:replacement.start()].split())
        end = len(spoken[:replacement.end()].split())
        target = replacement["item"].strip()
        previous = Menu.matches(tokens[:start], menu.items)
        if previous and Menu.resolve(target, menu.items):
            replacement_words = ["change", *tokenize(target), "to"]
            tokens = tokens[:start] + replacement_words + tokens[end:]
            tags = tags[:start] + ["O"] * len(replacement_words) + tags[end:]
        elif not previous and all(normalize(word) in FILLER or not word.isalnum() for word in tokens[:start]):
            tokens, tags = tokens[end:], tags[end:]
    for phrase in ("let me read it", "let me read this", "let me see"):
        stop = repair_end([normalize(word) for word in tokens], 0, phrase.split()) if tokens else None
        if stop is not None and Menu.matches(tokens[stop:], menu.items):
            tokens, tags = tokens[stop:], tags[stop:]
            break
    words = [normalize(word) for word in tokens]
    options = [option for item in menu.items for key in DIMENSIONS.values() for option in item[key]]
    revisions = [option for item in menu.items for key in ("sizes", "styles", "containers", "volumes") for option in item[key]]
    grouped = [choice for item in menu.items for group in item["option_groups"] for choice in group["choices"]]
    options.extend(grouped)
    revisions.extend(grouped)
    field_words = {word for item in menu.items for group in item["option_groups"] for word in normalize(group["name"]).split()}
    starts = menu.items + [option for item in menu.items for key in ("sizes", "styles") for option in item[key]]
    choices = sorted(((phrase.split(), action) for action, phrases in REPAIRS.items() for phrase in phrases), key=lambda row: -len(row[0]))
    active, active_tags, problems = [], [], []
    start = index = 0
    events = []
    while index < len(tokens):
        match = next(((end, action) for phrase, action in choices if (end := repair_end(words, index, phrase)) is not None), None)
        if match is None and index and words[index] == "no" and words[index - 1] not in {"and", "or", "with", "without"} and Menu.matches(tokens[:index], starts):
            following = words[index + 1:index + 2]
            if following and (following[0] in COUNT_WORDS | {"with", "without"} or following[0].isdigit() or any(entry["start"] == 0 for entry in Menu.matches(tokens[index + 1:], revisions))):
                match = (index + 1, "change")
        if words[index] == "remove" and any(entry["start"] <= 1 for entry in Menu.matches(tokens[index + 1:], menu.items)):
            match = (index + 1, "cancel")
        if match:
            cut = index
            if words[index] == "no" and match[1] == "change":
                while cut > start and words[cut - 1] in {",", "-", "—"}:
                    cut -= 1
                if cut > start and words[cut - 1] in {"a", "an"}:
                    cut -= 1
            events.append((tokens[start:cut], tags[start:cut], match[1]))
            index = match[0]
            start = index
        else:
            index += 1
    if not events:
        return tokens, tags, []
    events.append((tokens[start:], tags[start:], None))
    action = None
    for fragment, fragment_tags, next_action in events:
        if action == "change" and not fragment and next_action == "change":
            continue
        if action is None:
            active.extend(fragment)
            active_tags.extend(fragment_tags)
        elif action == "reset":
            active, active_tags = fragment, fragment_tags
            problems.clear()
        else:
            labeled = [span(active, field, left, right) for field, left, right in entities(active_tags)]
            known = anchors(active, labeled, menu)
            incoming = Menu.matches(fragment, menu.items)
            reference = incoming[0] if incoming else None
            to = next((i for i, word in enumerate(fragment) if normalize(word) == "to"), None)
            explicit = reference and to is not None and reference["end"] <= to
            option_reference = Menu.matches(fragment[:to], options) if to is not None else []
            replaced = {option["id"] for entry in option_reference for option in entry["options"]}
            if action == "change" and (explicit or option_reference or to is not None and all(normalize(word) in FILLER | field_words | {"size", "quantity"} for word in fragment[:to])):
                fragment, fragment_tags = fragment[to + 1:], fragment_tags[to + 1:]
                incoming = Menu.matches(fragment, menu.items)
            extra, extra_tags = [], []
            if action == "change" and incoming:
                before = [i for i in range(incoming[0]["start"]) if normalize(fragment[i]) in {"and", "then", ",", ";"}]
                cut = before[-1] + 1 if before else None
                if cut is None and len(incoming) > 1:
                    labels = [span(fragment, field, begin, end) for field, begin, end in entities(fragment_tags)]
                    cut = windows(fragment, incoming, labels)[0][1]
                if cut is not None:
                    extra, extra_tags = fragment[cut:], fragment_tags[cut:]
                    fragment, fragment_tags = fragment[:cut], fragment_tags[:cut]
                    incoming = Menu.matches(fragment, menu.items)
            target = len(known) - 1
            target_reference = reference if explicit else incoming[0] if incoming else None
            matching = [i for i, old in enumerate(known) if action != "undo" and target_reference and {item["id"] for item in old["options"]} & {item["id"] for item in target_reference["options"]}]
            if matching:
                target = matching[-1]
            elif action == "change" and not target_reference and len(known) > 1:
                compatible = [i for i, entry in enumerate(known) if len(entry["options"]) == 1 and Menu.matches(fragment, [option for key in DIMENSIONS.values() for option in entry["options"][0][key]] + [choice for group in entry["options"][0]["option_groups"] for choice in group["choices"]])]
                if len(compatible) == 1:
                    matching = compatible
                    target = compatible[0]
            ambiguous = action != "undo" and (len(matching) > 1 or (len(known) > 1 and not matching) or (action == "cancel" and incoming and not matching))
            if action == "cancel" and target_reference and any(normalize(word) in COUNT_WORDS or word.isdigit() for word in fragment[:target_reference["start"]]):
                ambiguous = True
            if ambiguous or (not known and action in {"cancel", "undo"}):
                problems.append({"code": "ambiguous_correction"})
                active.extend(fragment + extra)
                active_tags.extend(fragment_tags + extra_tags)
            elif not known:
                if any(normalize(word) not in FILLER | COUNT_WORDS and not Menu.matches([word], options) and word.isalnum() for word in active):
                    problems.append({"code": "incomplete_correction"})
                active, active_tags = fragment + extra, fragment_tags + extra_tags
            else:
                bounds = windows(active, known, labeled)
                left, right = bounds[target]
                anchor = known[target]
                if action in {"cancel", "undo"}:
                    if action == "cancel" and target_reference:
                        fragment, fragment_tags = fragment[target_reference["end"]:], fragment_tags[target_reference["end"]:]
                    if right == len(active) and not fragment:
                        while left and normalize(active[left - 1]) in {"and", "then", ",", ";"}:
                            left -= 1
                    active = active[:left] + active[right:] + fragment
                    active_tags = active_tags[:left] + active_tags[right:] + fragment_tags
                else:
                    incoming_labels = [span(fragment, field, begin, end) for field, begin, end in entities(fragment_tags)]
                    first = incoming[0] if incoming else None
                    same = first and len(first["options"]) == len(anchor["options"]) == 1 and first["options"][0]["id"] == anchor["options"][0]["id"]
                    if first and not same:
                        if len(first["options"]) == 1 and not any(entry["field"] == "NUMBER" for entry in details(fragment, incoming_labels, 0, len(fragment), first, first["options"][0])):
                            counts = [entry for entry in details(active, labeled, left, right, anchor, anchor["options"][0] if anchor["options"] else {}) if entry["field"] == "NUMBER"]
                            indices = [i for entry in counts for i in range(entry["start"], entry["end"])]
                            fragment, fragment_tags = [active[i] for i in indices] + fragment, [active_tags[i] for i in indices] + fragment_tags
                        active = active[:left] + fragment + active[right:] + extra
                        active_tags = active_tags[:left] + fragment_tags + active_tags[right:] + extra_tags
                    elif len(anchor["options"]) != 1:
                        try:
                            quantity(" ".join(word for word in fragment if normalize(word) not in FILLER and word.isalnum()))
                        except ValueError:
                            problems.append({"code": "ambiguous_correction"})
                        else:
                            local = {**anchor, "start": anchor["start"] - left, "end": anchor["end"] - left,
                                     "options": [anchor["options"][0] if anchor["options"] else {"customizations": []}]}
                            revised, revised_tags, issues = revise_details(active[left:right], active_tags[left:right], local, fragment, fragment_tags, first, replaced)
                            problems.extend(issues)
                            active = active[:left] + revised + active[right:] + extra
                            active_tags = active_tags[:left] + revised_tags + active_tags[right:] + extra_tags
                    else:
                        local = {**anchor, "start": anchor["start"] - left, "end": anchor["end"] - left}
                        revised, revised_tags, issues = revise_details(active[left:right], active_tags[left:right], local, fragment, fragment_tags, first, replaced)
                        problems.extend(issues)
                        active = active[:left] + revised + active[right:] + extra
                        active_tags = active_tags[:left] + revised_tags + active_tags[right:] + extra_tags
        action = next_action
    return active, active_tags, problems


def quantity(text):
    """Parse a positive item count."""
    words = normalize(text).replace("-", " ").split()
    if words[:1] == ["another"]:
        words = words[1:] or ["one"]
    if words in (["a"], ["an"]):
        return 1
    if words in (["a", "couple"], ["a", "couple", "of"], ["couple"]):
        return 2
    if words in (["a", "dozen"], ["dozen"]):
        return 12
    if len(words) == 1 and words[0].isdigit():
        return int(words[0])
    if len(words) == 1 and words[0] in UNITS | TENS:
        return (UNITS | TENS)[words[0]]
    if len(words) == 2 and words[0] in TENS and words[1] in UNITS and 0 < UNITS[words[1]] < 10:
        return TENS[words[0]] + UNITS[words[1]]
    raise ValueError(f"Unsupported quantity: {text}")


def overlap(first, second):
    """Check token-span overlap."""
    return first["start"] < second["end"] and second["start"] < first["end"]


def span(tokens, field, start, end):
    """Build a labeled token span."""
    return {"field": field, "start": start, "end": end, "text": " ".join(tokens[start:end])}


def vague_count_positions(tokens, start, end):
    """Locate uncertain quantities before an item."""
    phrases = [{"id": phrase, "name": phrase} for phrase in VAGUE_COUNTS]
    return {i for match in Menu.matches(tokens[start:end], phrases)
            for i in range(start + match["start"], start + match["end"])}


def anchors(tokens, labeled, menu):
    """Find known and unresolved items."""
    found = menu.match_items(tokens)
    descriptors = [option for item in menu.items for dimension in DIMENSIONS.values() for option in item[dimension]]
    descriptors += [choice for item in menu.items for group in item["option_groups"] for choice in group["choices"]]
    descriptors += [{"id": item["id"], "name": match[1]} for item in menu.items if (match := re.search(r"\(([^()]+)\)$", item["name"]))]
    for item in (entry for entry in labeled if entry["field"] == "ITEM"):
        if any(overlap(item, known) for known in found):
            continue
        following = [known for known in found if item["end"] <= known["start"] <= item["end"] + 4]
        known_details = Menu.matches(tokens[item["start"]:item["end"]], descriptors)
        covered = {index for match in known_details for index in range(match["start"], match["end"])}
        descriptive = known_details and all(index in covered or normalize(word) in {"and", "or", "with", "no", "without"} for index, word in enumerate(tokens[item["start"]:item["end"]]))
        if descriptive:
            if following and not any(normalize(word) in {"and", ",", ";"} for word in tokens[item["end"]:following[0]["start"]]):
                continue
            previous = [known for known in found if known["end"] <= item["start"]]
            if previous:
                between = tokens[previous[-1]["end"]:item["start"]]
                if any(normalize(word) in NEGATIVE | POSITIVE | {"size", "spice", "level", "style", "choice"} for word in between) and not any(entry["field"] == "NUMBER" and previous[-1]["end"] <= entry["start"] < item["start"] for entry in labeled):
                    continue
        found.append({**item, "options": []})
    found = sorted(found, key=lambda entry: entry["start"])
    for anchor, (start, end) in zip(found, windows(tokens, found, labeled)):
        variants = []
        for item in anchor["options"]:
            match = re.fullmatch(r"(.*?)\s*\(([^()]+)\)", item["name"])
            if match:
                variants.append({"id": item["id"], "name": match[2]})
        matches = Menu.matches(tokens[start:end], variants)
        positive = [match for match in matches if not context(tokens, start, start + match["start"], [])[0]]
        selected = {item["id"] for match in positive for item in match["options"]}
        if len(selected) == 1:
            anchor["options"] = [item for item in anchor["options"] if item["id"] in selected]
            anchor["variant_details"] = [span(tokens, "VARIANT", start + match["start"], start + match["end"]) for match in positive]
    return found


def windows(tokens, items, labeled):
    """Separate item clauses and prefixes."""
    boundaries = [0]
    for previous, current in zip(items, items[1:]):
        separators = [i for i in range(previous["end"], current["start"]) if normalize(tokens[i]) in {"and", "then", ",", ";", ".", "?", "!"}]
        prefixes = [entry["start"] for entry in labeled if entry["field"] in {"NUMBER", "SIZE"} and previous["end"] <= entry["start"] < current["start"]]
        prefixes.extend(index for index in range(previous["end"], current["start"]) if normalize(tokens[index]) in COUNT_WORDS or tokens[index].isdigit())
        sizes = [size for item in current["options"] for size in item["sizes"]]
        prefixes.extend(previous["end"] + entry["start"] for entry in Menu.matches(tokens[previous["end"]:current["start"]], sizes))
        boundaries.append(separators[-1] + 1 if separators else min(prefixes, default=current["start"]))
    return list(zip(boundaries, [*boundaries[1:], len(tokens)]))


def merge_restatement(tokens, tags, menu):
    """Replace a generic name with a more specific restatement."""
    items = Menu.matches(tokens, menu.items)
    discard = set()
    for first, second in zip(items, items[1:]):
        between = [normalize(word) for word in tokens[first["end"]:second["start"]]]
        if not between or not set(between) & {",", ".", "?"}:
            continue
        if set(between) - {",", ".", "?", "a", "an", "the"}:
            continue
        original = {item["id"] for item in first["options"]}
        revised = {item["id"] for item in second["options"]}
        if not revised < original:
            continue
        discard.update(range(first["start"], second["start"]))
    return ([word for i, word in enumerate(tokens) if i not in discard],
            [tag for i, tag in enumerate(tags) if i not in discard])


def bind_named_size(tokens, tags, menu):
    """Attach a trailing size reply to the dish it names."""
    spoken = " ".join(map(normalize, tokens))
    match = re.search(r" (?:[.,;!?]|and) " + NAMED_SIZE + "$", spoken)
    if not match:
        return tokens, tags
    cut = len(spoken[:match.start()].split())
    target = phrase_key(match["item"])
    labeled = [span(tokens, field, start, end) for field, start, end in entities(tags[:cut])]
    items = anchors(tokens[:cut], labeled, menu)
    matches = []
    for anchor, (left, right) in zip(items, windows(tokens[:cut], items, labeled)):
        names = [" ".join(tokens[anchor["start"]:anchor["end"]])]
        names.extend(item["name"].split(" (")[0] for item in anchor["options"])
        if target and any(phrase_key(name)[-len(target):] == target for name in names):
            matches.append((anchor, left, right))
    if len(matches) != 1:
        return tokens, tags
    anchor, left, right = matches[0]
    if any(normalize(word) in {"small", "medium", "large"} for word in tokens[left:right]):
        return tokens, tags
    size = match["size"]
    supported = any(Menu.resolve(size, item["sizes"]) or item["name"].lower().endswith(f"({size})")
                    for item in anchor["options"])
    if not supported:
        return tokens, tags
    at = anchor["start"]
    words = tokenize(size)
    size_tags = ["B-SIZE"] + ["I-SIZE"] * (len(words) - 1)
    return tokens[:at] + words + tokens[at:cut], tags[:at] + size_tags + tags[at:cut]


def resolve_named_restatement(tokens, tags, menu):
    """Use the menu name after an explicit spoken equivalence."""
    spoken = " ".join(map(normalize, tokens))
    match = re.search(r"\b(?:aka|also known as)\s+(?:(?:a|an|the)\s+)?", spoken)
    if not match:
        return tokens, tags
    position = len(spoken[:match.end()].split())
    matches = Menu.matches(tokens[position:], menu.items)
    if not matches or matches[0]["start"] != 0 or len(matches[0]["options"]) != 1:
        return tokens, tags
    # Only replace a short description in a direct request with a clear item name.
    request = re.search(r"\b(?:can|could|may) (?:i|we) (?:please )?(?:get|have)\b", spoken[:match.start()])
    if not request:
        return tokens, tags
    begin = len(spoken[:request.end()].split())
    old_name = tokens[begin:len(spoken[:match.start()].split())]
    words = [normalize(word) for word in old_name if word.isalnum()]
    qualifiers = {"with", "and", "or", "allergy", "allergic", "free", "vegan", "vegetarian",
                  "small", "medium", "large", "mild", "spicy", "hot", "extra", "light"}
    if not words or len(words) > 6 or set(words) & (NEGATIVE | qualifiers):
        return tokens, tags
    # Preserve a spoken count. Leave other field-bearing prefixes for clarification.
    count_end = begin
    while count_end < begin + len(old_name) and (normalize(tokens[count_end]) in COUNT_WORDS or tokens[count_end].isdigit()):
        count_end += 1
    if any(tag not in {"O", "B-ITEM", "I-ITEM", "B-TOPPING", "I-TOPPING"} for tag in tags[count_end:begin + len(old_name)]):
        return tokens, tags
    request_start = begin - len(request[0].split())
    prefix = 2 if request_start == 2 and tokens[1] == "," and normalize(tokens[0]) in {"man", "hey", "hi"} else 0
    return tokens[prefix:count_end] + tokens[position:], tags[prefix:count_end] + tags[position:]


def variant_question(candidates):
    """Identify explicit menu choices for an ambiguous dish name."""
    if len(candidates) < 2 or any(not item.get("available", True) for item in candidates):
        return None
    names = [re.fullmatch(r"(.*?)\s*\(([^()]+)\)", item["name"]) for item in candidates]
    if not all(names) or len({name[1].casefold() for name in names}) != 1:
        shared = set.intersection(*(set(phrase_key(item["name"])) for item in candidates))
        if len(shared) >= 2:
            return "item", {item["id"]: item["name"] for item in candidates}
        return None
    labels = {item["id"]: name[2] for item, name in zip(candidates, names)}
    values = {label.lower() for label in labels.values()}
    if len(values) != len(candidates):
        return None
    if values <= {"small", "medium", "large", "extra large"}:
        return "size", labels
    if values <= {"mild", "medium", "hot", "spicy", "extra spicy"}:
        return "spice_level", labels
    if values <= {"hot", "iced", "cold"}:
        return "temperature", labels
    return None


def details(tokens, labeled, start, end, anchor, item):
    """Recover menu-supported detail spans."""
    recovered = []
    for field, dimension in DIMENSIONS.items():
        for match in Menu.matches(tokens[start:end], item.get(dimension, [])):
            entry = span(tokens, field, start + match["start"], start + match["end"])
            if not overlap(entry, anchor):
                recovered.append(entry)
    for group in item.get("option_groups", []):
        for match in Menu.matches(tokens[start:end], group["choices"]):
            entry = span(tokens, "OPTION:" + group["id"], start + match["start"], start + match["end"])
            if not overlap(entry, anchor):
                recovered.append(entry)
    for match in Menu.matches(tokens[start:end], AMOUNTS):
        entry = span(tokens, "MODIFIER", start + match["start"], start + match["end"])
        if not overlap(entry, anchor) and not any(overlap(entry, known) for known in recovered):
            recovered.append(entry)
    for entry in labeled:
        if start <= entry["start"] and entry["end"] <= end and entry["field"] != "ITEM" and not overlap(entry, anchor):
            if not any(overlap(entry, known) for known in recovered):
                recovered.append(entry)
    occupied = {index for entry in [anchor, *recovered] for index in range(entry["start"], entry["end"])}
    index = start
    while index < end:
        word = normalize(tokens[index])
        if index not in occupied and (word in COUNT_WORDS or word.isdigit()):
            stop = index + 1
            while stop < end and stop not in occupied and normalize(tokens[stop]) in COUNT_WORDS | {"-"}:
                stop += 1
            recovered.append(span(tokens, "NUMBER", index, stop))
            index = stop
        else:
            index += 1
    merged = []
    for entry in sorted(recovered, key=lambda entry: (entry["start"], entry["end"])):
        if merged and entry["field"] == merged[-1]["field"] == "NUMBER" and (merged[-1]["end"] == entry["start"] or tokens[merged[-1]["end"]:entry["start"]] == ["-"]):
            merged[-1] = span(tokens, "NUMBER", merged[-1]["start"], entry["end"])
        else:
            merged.append(entry)
    topping_starts = {
        entry["start"] for entry in merged if entry["field"] in {"TOPPING", "NOT_TOPPING"}
    }
    return [
        entry for entry in merged
        if not (
            entry["field"] == "NUMBER"
            and entry["start"] >= anchor["end"]
            and entry["end"] in topping_starts
            and normalize(entry["text"]) in {"a", "an"}
        )
    ]


def context(tokens, start, end, modifiers):
    """Read ingredient negation and amounts."""
    negative = None
    negation_at = None
    amount = None
    negated_amount = False
    by_start = {entry["start"]: entry for entry in modifiers if entry["end"] <= end}
    index = start
    while index < end:
        if index in by_start:
            modifier = by_start[index]
            matches = Menu.resolve(modifier["text"], AMOUNTS)
            amount = matches[0]["id"] if len(matches) == 1 else modifier["text"]
            immediate = negation_at is not None and all(normalize(word) in {"the", "any", "want", "need"} for word in tokens[negation_at + 1:index])
            negated_amount = modifier["field"] == "NOT_MODIFIER" or bool(negative and immediate)
            negative = False
            index = modifier["end"]
            continue
        word = normalize(tokens[index])
        if word in NEGATIVE:
            negative, negation_at = True, index
        elif word in POSITIVE:
            negative, negation_at = False, None
        index += 1
    return negative, amount, negated_amount


def food_notes(tokens, menu, items, windows_, issues, serving):
    """Attach unresolved food requests and explicit serving instructions."""
    notes = list(serving)
    for entry in issues:
        if entry["code"] == "no_items_recognized" and entry.get("candidates"):
            notes.append({"line": None, "code": entry["code"], "text": entry["text"],
                          "choices": {key: menu.by_id[key]["name"] for key in entry["candidates"]},
                          "requires_review": True})
            continue
        if entry["code"] not in FOOD_NOTE_ISSUES:
            continue
        number = entry["line"]
        start, end = windows_[number - 1]
        spoken = " ".join(tokens[start:end]).strip(" ,.!?")
        text = entry.get("note_text") or entry.get("text") or " ".join(
            tokens[items[number - 1]["start"]:items[number - 1]["end"]])
        choices = entry.get("choice_labels") or {key: menu.by_id[key]["name"] for key in entry.get("candidates", [])}
        note = {"line": number, "code": entry["code"], "text": text, "spoken_context": spoken,
                "requires_review": True}
        if choices:
            note["choices"] = choices
        if "field" in entry:
            note["field"] = entry["field"]
        notes.append(note)
    return notes


def item_confirmation(tokens, menu):
    """Suggest a name for a short, otherwise unresolved item request."""
    spoken = " ".join(map(normalize, tokens)).strip(" ,.!?")
    match = re.fullmatch(
        r"(?:(?:okay|ok|alright|yeah)\b[ ,]*)?(?:(?:(?:can|could|may) (?:i|we)(?: please)? "
        r"(?:get|have)|let me get|i(?:'d like| want| would like)) )?"
        r"(?:(?P<count>a|an|one|two|three|four|five|six|seven|eight|nine|ten|[1-9]\d*) )?"
        r"(?:(?P<restart>[\w]+) , (?=(?P=restart)\b))?(?P<dish>[\w]+(?: [\w]+){0,4}?)(?: please)?", spoken)
    if not match:
        return None
    dish = match["dish"]
    qualifier = ""
    if dish.split()[0] in {"mild", "spicy", "small", "medium", "large"} and len(dish.split()) > 1:
        qualifier, dish = dish.split(" ", 1)
    words = set(dish.split())
    if words & (FILLER | COUNT_WORDS | NEGATIVE | {"allergic", "allergy", "free", "vegan", "vegetarian",
                                                  "decaf", "small", "large", "medium", "extra", "light",
                                                  "mild", "spicy", "gluten", "dairy", "nut", "nuts"}):
        return None
    name = menu.confirmation_name(dish)
    if name is None:
        return None
    return {"line": None, "field": "confirm_item", "question": f"Did you mean {name}?",
            "choices": ["yes", "no"], "confirmed_text": " ".join(filter(None, (match["count"], qualifier, name)))}


def clean_restatements(tokens, tags, menu):
    """Remove isolated fragments repeated beside a complete menu name."""
    discard, ignored = set(), []
    for anchor in menu.match_items(tokens):
        if len(anchor["options"]) != 1:
            continue
        item = anchor["options"][0]
        name = phrase_key(" ".join(tokens[anchor["start"]:anchor["end"]]))
        options = [option for dimension in DIMENSIONS.values() for option in item[dimension]]
        options += [choice for group in item["option_groups"] for choice in group["choices"]]
        for start, end in ((0, anchor["start"]), (anchor["end"], len(tokens))):
            fragment = tokens[start:end]
            if not any(word in {".", ",", "?", "!", "…"} for word in fragment):
                continue
            key = phrase_key(" ".join(fragment))
            if (not key or len(key) >= len(name) or set(key) & (NEGATIVE | COUNT_WORDS | {"free", "vegan", "vegetarian", "decaf"})
                    or any(word.isdigit() for word in key)):
                continue
            if not any(name[i:i + len(key)] == key for i in range(len(name) - len(key) + 1)):
                continue
            if Menu.matches(fragment, menu.items) or Menu.matches(fragment, options):
                continue
            discard.update(range(start, end))
            ignored.append({"text": " ".join(fragment), "reason": "repeated_menu_fragment"})
    return ([word for i, word in enumerate(tokens) if i not in discard],
            [tag for i, tag in enumerate(tags) if i not in discard], ignored)


def structure_order(tokens, tags, menu, tagger=None):
    """Group labels and validate menu choices."""
    if len(tokens) != len(tags) or any(tag not in LABELS for tag in tags):
        raise ValueError("Order tokens and shared labels must match")
    tokens, tags, dialogue = prepare_turn(tokens, tags, menu)
    if tagger is not None and tokens and (dialogue["ignored_spans"] or dialogue["menu_questions"]):
        tags = tagger.tag(tokens)
    if dialogue["intent"] in {"context", "menu_question"}:
        return {"menu_id": menu.id, "lines": [], "needs_clarification": False, "issues": [],
                "clarifications": [], "status": "non_order" if dialogue["intent"] == "context" else "menu_question",
                "order_text": "", "item_spans": [], "notes": [], **dialogue}
    tokens, tags = resolve_named_restatement(tokens, tags, menu)
    tokens, tags, restatements = clean_restatements(tokens, tags, menu)
    dialogue["ignored_spans"].extend(restatements)
    tokens, tags, problems = repair_utterance(tokens, tags, menu)
    tokens, tags = bind_named_size(tokens, tags, menu)
    tokens, tags = merge_restatement(tokens, tags, menu)
    spoken = " ".join(map(normalize, tokens))
    trailing_start = len(tokens)
    trailing = re.search(r"\b(?:and|then|also|plus)\s+(?:a|an|one|two|three|\d+)(?:\s+(?:small|medium|large))?\s*(?:[.,!?…]\s*)*$", spoken)
    if trailing:
        start = len(spoken[:trailing.start()].split())
        if Menu.matches(tokens[:start], menu.items):
            trailing_start = start
            problems.append({"code": "incomplete_request", "text": " ".join(tokens[trailing_start:])})
    labeled = [span(tokens, field, start, end) for field, start, end in entities(tags)]
    items = anchors(tokens, labeled, menu)
    issues, lines = list(problems), []
    windows_ = windows(tokens, items, labeled)
    serving, serving_positions = [], set()
    if items:
        for match in Menu.matches(tokens, SERVING_NOTES):
            if any(overlap(match, item) for item in items):
                continue
            # A negated serving instruction needs review as part of the original request.
            if match["start"] and normalize(tokens[match["start"] - 1]) in NEGATIVE:
                continue
            choice = match["options"][0]["id"]
            line_number = next((number for number, (start, end) in enumerate(windows_, 1)
                                if start <= match["start"] < end), None)
            if choice != "cut_in_half":
                line_number = None
            serving.append({"line": line_number, "code": choice,
                            "text": " ".join(tokens[match["start"]:match["end"]]), "requires_review": False})
            serving_positions.update(range(match["start"], match["end"]))

    def issue(code, line=None, **values):
        entry = {"code": code, **({"line": line} if line is not None else {}), **values}
        if entry not in issues:
            issues.append(entry)

    if not items:
        words = [word for word in tokens if normalize(word) not in FILLER | COUNT_WORDS and any(c.isalnum() for c in word)]
        candidates = menu.suggestions(" ".join(words))
        issue("no_items_recognized", text=" ".join(tokens), candidates=candidates)
    if {"dine_in", "takeout"} <= {note["code"] for note in serving}:
        issue("conflicting_serving_instructions")
    for match in re.finditer(r"\b(?:i'll|i will|i would|i'd|we'll|we will) (?:also )?(?:have|get|take|like) (?:one of )?(?:that|those|it|them)\b", " ".join(map(normalize, tokens))):
        if not items or dialogue["menu_questions"] or " also " in match[0]:
            issue("context_required", text=match[0])
    if len(items) > 1 and any(normalize(word) in {"both", "each", "either"} for word in tokens):
        issue("ambiguous_shared_details")
    for left, right in zip(items, items[1:]):
        for index in range(left["end"], right["start"]):
            if normalize(tokens[index]) != "or":
                continue
            after = tokens[index + 1:right["start"]]
            joined_later = any(normalize(word) in {"and", "then", ",", ";"} for word in after)
            options = [option for item in left["options"] for option in item["customizations"]]
            negative_list = context(tokens, left["end"], index, [])[0] and Menu.matches(after, options)
            if not joined_later and not negative_list:
                issue("alternative_items")

    for number, (anchor, (start, end)) in enumerate(zip(items, windows_), 1):
        candidates = anchor["options"]
        requested = " ".join(tokens[anchor["start"]:anchor["end"]])
        item = candidates[0] if len(candidates) == 1 else {}
        line = {"menu_item_id": item.get("id"), "quantity": 1, "size": NOT_MENTIONED, "customizations": []}
        prefix = [normalize(word) for word in tokens[items[number - 2]["end"] if number > 1 else 0:anchor["start"]]]
        conjunction = max((i for i, word in enumerate(prefix) if word in {"and", "also", "plus", "then"}), default=-1)
        prefix = " ".join(prefix[conjunction + 1:])
        if re.search(r"\b(?:don't|dont|won't|wont|wouldn't|wouldnt|not|never) (?:want|need|order|include|add|have)\b", prefix):
            issue("negated_item_request", number)
        if not item:
            line["requested_item"] = requested
            variant = variant_question(candidates)
            if variant:
                field, labels = variant
                issue("missing_variant", number, field=field, choices=list(labels), choice_labels=labels)
            else:
                issue("ambiguous_item" if candidates else "unknown_item", number, text=requested, candidates=[option["id"] for option in candidates] or menu.suggestions(requested))
        elif not item.get("available", True):
            issue("unavailable_item", number, item_id=item["id"])
        found = details(tokens, labeled, start, end, anchor, item)
        found = [entry for entry in found if not any(i in serving_positions for i in range(entry["start"], entry["end"]))]
        if end > trailing_start:
            found = [entry for entry in found if entry["end"] <= trailing_start]
        vague_positions = vague_count_positions(tokens, start, anchor["start"])
        if vague_positions:
            found = [entry for entry in found if not any(i in vague_positions for i in range(entry["start"], entry["end"]))]
        variant_details = anchor.get("variant_details", [])
        variant_positions = {i for entry in variant_details for i in range(entry["start"], entry["end"])}
        found = [entry for entry in found if not any(overlap(entry, variant) for variant in variant_details)]
        if len(variant_details) == 1 and normalize(variant_details[0]["text"]) in {"small", "medium", "large", "extra large"}:
            line["size"] = normalize(variant_details[0]["text"])
        group_handled = set()
        for group in item.get("option_groups", []):
            matches = [match for match in Menu.matches(tokens[start:end], group["choices"])
                       if not overlap({"start": start + match["start"], "end": start + match["end"]}, anchor)]
            choices, excluded = set(), set()
            for match in matches:
                negative = context(tokens, anchor["end"] if start + match["start"] >= anchor["end"] else start,
                                   start + match["start"], [entry for entry in found if entry["field"] in {"MODIFIER", "NOT_MODIFIER"}])[0]
                (excluded if negative else choices).update(option["id"] for option in match["options"])
                for option in match["options"]:
                    if not negative and not option.get("available", True):
                        issue("unavailable_option", number, field=group["id"], option_id=option["id"])
            choices = sorted(choices)
            if excluded:
                line.setdefault("excluded_options", {})[group["id"]] = sorted(excluded)
            if excluded.intersection(choices):
                issue("conflicting_option", number, field=group["id"], values=sorted(excluded.intersection(choices)))
            value = choices if group.get("multi_select") and choices else choices[0] if len(choices) == 1 else NOT_MENTIONED
            line.setdefault("options", {})[group["id"]] = value
            if len(choices) > 1 and not group.get("multi_select"):
                issue("conflicting_option", number, field=group["id"], values=choices)
            if not choices and group.get("required"):
                issue("missing_option", number, field=group["id"], choices=[entry["id"] for entry in group["choices"]])
            group_handled.update(i for match in matches for i in range(start + match["start"], start + match["end"]))
        found = [entry for entry in found if not any(i in group_handled for i in range(entry["start"], entry["end"]))]
        for index, entry in enumerate(found):
            if any(other["field"] != entry["field"] and overlap(entry, other) for other in found[index + 1:]):
                issue("ambiguous_detail", number, text=entry["text"])
        handled = set(range(anchor["start"], anchor["end"])) | group_handled | variant_positions | vague_positions | serving_positions
        handled.update(range(trailing_start, end))
        modifiers = [entry for entry in found if entry["field"] in {"MODIFIER", "NOT_MODIFIER"}]
        counts = [entry for entry in found if entry["field"] == "NUMBER"]
        used_modifiers = set()
        for entry in found:
            handled.update(range(entry["start"], entry["end"]))
        if counts:
            if len(counts) > 1 and all(entry["end"] <= anchor["start"] for entry in counts):
                pause_words = {"oh", "yeah", "yes", "okay", "ok", "um", "uh"}
                values = {normalize(entry["text"]) for entry in counts}
                bridges = [tokens[left["end"]:right["start"]] for left, right in zip(counts, counts[1:])]
                if len(values) == 1 and all(
                    bridge and all(normalize(word) in pause_words or word == "," for word in bridge)
                    for bridge in bridges
                ):
                    counts = counts[-1:]
            count = counts[0]
            bridge = " ".join(normalize(word) for word in tokens[anchor["end"]:count["start"]] if word.isalnum())
            suffix = " ".join(normalize(word) for word in tokens[count["end"]:end] if word.isalnum())
            reference = re.fullmatch(r"(?:(?:can|could|may) (?:i|we) (?:have|get)|(?:i|we) (?:want|need|will take)|make it)", bridge)
            reference = reference and re.fullmatch(r"of (?:them|those|these)(?: please)?", suffix)
            request_after_count = re.search(
                r"\b(?:can|could|may) (?:i|we) (?:please )?(?:get|have)\b",
                " ".join(normalize(word) for word in tokens[count["end"]:anchor["start"]]),
            )
            stray_count = (request_after_count and count["start"] > start and count["text"].isdigit()
                           and int(count["text"]) > 10)
            valid_position = (count["end"] <= anchor["start"] and not stray_count
                              or bool(bridge) and all(word in {"x", "times", "quantity", "of"} for word in bridge.split())
                              or reference)
            try:
                line["quantity"] = quantity(count["text"])
                signed_negative = count["start"] > start and tokens[count["start"] - 1] in {"-", "−"}
                if line["quantity"] <= 0 or len(counts) != 1 or not valid_position or signed_negative:
                    raise ValueError("Ambiguous quantity")
            except ValueError:
                line["quantity"] = None
                issue("invalid_quantity", number, text=" ".join(entry["text"] for entry in counts))
            if reference:
                handled.update(range(anchor["end"], end))
        if vague_positions:
            line["quantity"] = NOT_MENTIONED
            issue("missing_quantity", number, field="quantity", choices=[])
        for field, key in (("SIZE", "size"), ("STYLE", "style"), ("NOT_STYLE", "excluded_styles"), ("CONTAINER", "container"), ("VOLUME", "volume")):
            values = [entry for entry in found if entry["field"] == field or (field == "NOT_STYLE" and entry["field"] == "STYLE" and context(tokens, start, entry["start"], modifiers)[0])]
            if field == "STYLE":
                values = [entry for entry in values if not context(tokens, start, entry["start"], modifiers)[0]]
            resolved = []
            for entry in values:
                options = item.get(DIMENSIONS[field.removeprefix("NOT_")], [])
                matches = Menu.resolve(entry["text"], options)
                if len(matches) != 1:
                    issue(f"unsupported_{key}", number, text=entry["text"])
                    line[f"requested_{key}"] = entry["text"]
                    if key == "size":
                        line["size"] = None
                else:
                    resolved.append(matches[0]["id"])
                    if not matches[0].get("available", True) and field != "NOT_STYLE":
                        issue(f"unavailable_{key}", number, text=entry["text"])
            if resolved:
                if field == "NOT_STYLE":
                    line[key] = sorted(set(resolved))
                elif len(set(resolved)) > 1:
                    issue(f"conflicting_{key}", number, values=sorted(set(resolved)))
                    line[key] = None
                else:
                    line[key] = resolved[0]
        for field in item.get("required_fields", []):
            if field == "quantity":
                if not counts:
                    line[field] = NOT_MENTIONED
                    issue("missing_quantity", number, field=field, choices=[])
            elif field not in line or line[field] == NOT_MENTIONED:
                line[field] = NOT_MENTIONED
                issue(f"missing_{field}", number, field=field, choices=[entry["id"] for entry in item[DIMENSIONS[field.upper()]]])
        if any(size["id"] == line["size"] and not size.get("available", True) for size in item.get("sizes", [])):
            issue("unavailable_size", number, text=line["size"])
        if line.get("style") in line.get("excluded_styles", []):
            issue("conflicting_style", number)
        previous_end = start
        previous_negative = None
        for entry in (entry for entry in found if entry["field"] in {"TOPPING", "NOT_TOPPING"}):
            negative, amount, negated_amount = context(tokens, previous_end, entry["start"], modifiers)
            if negative is None:
                negative = previous_negative if previous_negative is not None else entry["field"] == "NOT_TOPPING"
            if previous_negative is not None and not negative and "or" in [normalize(word) for word in tokens[previous_end:entry["start"]]]:
                issue("alternative_customizations", number)
            recent_modifiers = [modifier for modifier in modifiers if previous_end <= modifier["start"] and modifier["end"] <= entry["start"]]
            used_modifiers.update(modifier["start"] for modifier in recent_modifiers)
            matches = Menu.resolve(entry["text"], item.get("customizations", []))
            custom = {"option_id": matches[0]["id"] if len(matches) == 1 else None, "action": "remove" if negative else "add"}
            if len(matches) != 1:
                custom["requested_option"] = entry["text"]
                note_text = " ".join(word for word in (("without" if negative else amount), entry["text"]) if word)
                issue("unsupported_customization", number, text=entry["text"], note_text=note_text)
            else:
                option = matches[0]
                if custom["action"] not in option["actions"]:
                    issue("unsupported_action", number, option_id=option["id"], action=custom["action"])
                if not negative and not option.get("available", True):
                    issue("unavailable_customization", number, option_id=option["id"])
                if amount:
                    if negated_amount:
                        if amount != "extra":
                            issue("unsupported_negated_amount", number, text=amount)
                        amount = "regular"
                    custom["amount"] = amount
                    if negative or amount not in option["amounts"]:
                        issue("unsupported_amount", number, option_id=option["id"], amount=amount)
            if custom["option_id"] is not None and any(old["option_id"] == custom["option_id"] and old != custom for old in line["customizations"]):
                issue("conflicting_customization", number, text=entry["text"])
            if custom not in line["customizations"]:
                line["customizations"].append(custom)
            previous_end, previous_negative = entry["end"], negative
        for modifier in modifiers:
            if modifier["start"] not in used_modifiers:
                issue("orphan_modifier", number, text=modifier["text"])
        for index in range(start, end):
            word = normalize(tokens[index])
            if index in handled or word not in NEGATIVE | {"with", "add", "include"}:
                continue
            targets = [entry for entry in found if entry["start"] > index and entry["field"] not in {"NUMBER", "SIZE"}]
            if not targets and not any(position > index for position in group_handled) and (word in NEGATIVE or number == len(items)):
                issue("incomplete_customization", number, text=tokens[index])
        trailing = [index for index in range(start, end) if any(character.isalnum() for character in tokens[index])]
        if end == len(tokens) and trailing and trailing[-1] not in handled and normalize(tokens[trailing[-1]]) in {"and", "or", "then"}:
            issue("incomplete_request", number)
        dimension_cues = {"size", "spice", "level", "style", "bread", "choice"} if variant_details or group_handled else set()
        unknown = [tokens[index] for index in range(start, end) if index not in handled and normalize(tokens[index]) not in FILLER | dimension_cues and any(character.isalnum() for character in tokens[index])]
        if unknown:
            issue("unrecognized_text", number, text=" ".join(unknown))
            # Retain unresolved modifiers explicitly linked to the current food.
            positions = [index for index in range(anchor["end"], end) if index not in handled and
                         normalize(tokens[index]) not in FILLER | dimension_cues and tokens[index].isalnum()]
            for index in positions:
                cue = index - 1
                while cue >= anchor["end"] and normalize(tokens[cue]) in {"the", "a", "an", "some", "extra", "light"}:
                    cue -= 1
                if cue >= anchor["end"] and normalize(tokens[cue]) in {"with", "without", "add", "no", "hold"}:
                    stop = index + 1
                    while (stop < end and stop not in serving_positions and
                           normalize(tokens[stop]) not in {"and", "or", "then", "but", "please", "with", "without", "no"} and
                           tokens[stop].isalnum()):
                        stop += 1
                    serving.append({"line": number, "code": "unresolved_food_detail",
                                    "text": " ".join(tokens[cue:stop]), "requires_review": True})
        variant = {key: value for key, value in line.items() if key != "quantity"}
        if item and any({key: value for key, value in previous.items() if key != "quantity"} == variant for previous in lines):
            previous = items[number - 2]
            between = {normalize(word) for word in tokens[previous["end"]:anchor["start"]]}
            if not between & {"and", "also", "plus", "another", "add", "additional", "then"}:
                issue("ambiguous_repeated_item", number)
        lines.append(line)
    questions = [{"line": entry["line"], "field": entry.get("field", entry["code"].removeprefix("missing_")),
                  "choices": entry.get("choices", []),
                  "question": "How many would you like?" if entry["code"] == "missing_quantity" else f"Which {entry.get('field', entry['code'].removeprefix('missing_')).replace('_', ' ')} would you like?"}
                 for entry in issues if entry["code"].startswith("missing_")]
    for entry in issues:
        if entry["code"] in {"ambiguous_item", "unknown_item", "no_items_recognized"} and (entry["code"] != "no_items_recognized" or entry["candidates"]):
            choices = entry["candidates"]
            questions.append({"line": entry.get("line"), "field": "item", "choices": choices,
                              "choice_labels": {key: menu.by_id[key]["name"] for key in choices},
                              "question": f"Which menu item did you mean by {entry['text']}?"})
        elif entry["code"] == "context_required":
            questions.append({"line": None, "field": "context", "choices": [], "question": "Which item are you referring to?"})
        elif entry["code"] == "invalid_quantity":
            questions.append({"line": entry["line"], "field": "quantity", "choices": [],
                              "question": "How many would you like?"})
        elif entry["code"] == "incomplete_request":
            questions.append({"line": entry.get("line"), "field": "item", "choices": [], "question": "What else would you like?"})
        elif entry["code"] == "missing_variant":
            question = next(q for q in questions if q["line"] == entry["line"] and q["field"] == entry["field"])
            question["choice_labels"] = entry["choice_labels"]
            question["selects_item"] = True
        elif entry["code"] in {"unrecognized_text", "unsupported_customization", "incomplete_customization"}:
            number = entry.get("line")
            item = menu.by_id.get(lines[number - 1]["menu_item_id"]) if number else None
            name = item["name"] if item else "this order"
            text = entry["text"]
            question = (f'What would you like to add or remove from {name} after “{text}”?' if entry["code"] == "incomplete_customization"
                        else f'I could not match “{text}” for {name}. Is that a change to this item or another item?')
            questions.append({"line": number, "field": "unresolved_request", "choices": [],
                              "requested_text": text, "question": question})
    status = "needs_clarification" if issues else "needs_response" if dialogue["menu_questions"] else "ready"
    if not items:
        options = [option for item in menu.items for dimension in DIMENSIONS.values() for option in item[dimension]]
        options += [choice for item in menu.items for group in item["option_groups"] for choice in group["choices"]]
        known = {normalize(word) for option in options for word in tokenize(option["name"])}
        meaningful = {normalize(word) for word in tokens if any(c.isalnum() for c in word)}
        if meaningful and meaningful <= known | COUNT_WORDS | FILLER | {"regular", "size", "spice", "level", "one", "ones"}:
            status = "needs_context"
            dialogue["intent"] = "clarification_reply"
            questions.append({"line": None, "field": "context", "choices": [], "question": "Which item is this for?"})
    if issues and not questions:
        unmatched = next((entry.get("text") for entry in issues if entry["code"] == "no_items_recognized"), None)
        question = f'I could not match “{unmatched}” to this menu. Which menu item would you like?' if unmatched else "Could you repeat the item or change you wanted?"
        questions.append({"line": None, "field": "repeat", "choices": [], "question": question})
    if (len(lines) <= 1 and not any(line["menu_item_id"] for line in lines) and not dialogue["menu_questions"]
            and issues and all(entry["code"] in {"no_items_recognized", "unknown_item", "unrecognized_text"} for entry in issues)):
        confirmation = item_confirmation(tokens, menu)
        if confirmation:
            questions = [confirmation]
    return {"menu_id": menu.id, "lines": lines, "needs_clarification": bool(issues), "issues": issues,
            "clarifications": questions, "status": status,
            "order_text": " ".join(tokens), "item_spans": [[item["start"], item["end"]] for item in items],
            "notes": food_notes(tokens, menu, items, windows_, issues, serving), **dialogue}
