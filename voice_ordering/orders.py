"""Group word labels into menu orders."""

import re

from .menu import Menu
from .schema import LABELS
from .text import entities, normalize

UNITS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
COUNT_WORDS = set(UNITS) | set(TENS) | {"a", "an", "another", "couple", "dozen"}
AMOUNTS = [
    {"id": "extra", "name": "extra", "aliases": ["double", "more", "a bit more", "a lot", "a lot of", "lots of", "go heavy on the"]},
    {"id": "light", "name": "light", "aliases": ["a little", "a little bit", "a little bit of", "very little", "less", "easy on", "not many"]},
    {"id": "regular", "name": "regular", "aliases": ["normal"]},
]
NEGATIVE = {"no", "not", "without", "hold", "avoid", "skip", "remove", "except", "don't", "dont"}
POSITIVE = {"with", "add", "include", "plus", "but"}
FILLER = set("i i'd i'll would like want need please can could you get give me have order ordering for my the a an and or also then with without no not hold avoid skip remove except add include plus but of on top it make that comes come along as well x times quantity any thanks thank to try prefer wanted put in place do don't dont sure absolutely definitely okay ok yeah yep so wait right".split())
FILLER.update("may will we we're we'll gonna sir hi hello alright howdy there those".split())
DIMENSIONS = {"SIZE": "sizes", "STYLE": "styles", "CONTAINER": "containers", "VOLUME": "volumes", "TOPPING": "customizations"}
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
    for phrase in ("let me read it", "let me read this", "let me see"):
        stop = repair_end([normalize(word) for word in tokens], 0, phrase.split()) if tokens else None
        if stop is not None and Menu.matches(tokens[stop:], menu.items):
            tokens, tags = tokens[stop:], tags[stop:]
            break
    words = [normalize(word) for word in tokens]
    options = [option for item in menu.items for key in DIMENSIONS.values() for option in item[key]]
    revisions = [option for item in menu.items for key in ("sizes", "styles", "containers", "volumes") for option in item[key]]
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
            if action == "change" and (explicit or option_reference or to is not None and all(normalize(word) in FILLER | {"size", "quantity"} for word in fragment[:to])):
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
                compatible = [i for i, entry in enumerate(known) if len(entry["options"]) == 1 and Menu.matches(fragment, [option for key in DIMENSIONS.values() for option in entry["options"][0][key]])]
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
                        if len(first["options"]) == len(anchor["options"]) == 1 and not any(entry["field"] == "NUMBER" for entry in details(fragment, incoming_labels, 0, len(fragment), first, first["options"][0])):
                            counts = [entry for entry in details(active, labeled, left, right, anchor, anchor["options"][0]) if entry["field"] == "NUMBER"]
                            indices = [i for entry in counts for i in range(entry["start"], entry["end"])]
                            fragment, fragment_tags = [active[i] for i in indices] + fragment, [active_tags[i] for i in indices] + fragment_tags
                        active = active[:left] + fragment + active[right:] + extra
                        active_tags = active_tags[:left] + fragment_tags + active_tags[right:] + extra_tags
                    elif len(anchor["options"]) != 1:
                        problems.append({"code": "ambiguous_correction"})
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


def anchors(tokens, labeled, menu):
    """Find known and unresolved items."""
    found = Menu.matches(tokens, menu.items)
    descriptors = [option for item in menu.items for dimension in DIMENSIONS.values() for option in item[dimension]]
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
                if any(normalize(word) in NEGATIVE | POSITIVE for word in between) and not any(entry["field"] == "NUMBER" and previous[-1]["end"] <= entry["start"] < item["start"] for entry in labeled):
                    continue
        found.append({**item, "options": []})
    return sorted(found, key=lambda entry: entry["start"])


def windows(tokens, items, labeled):
    """Separate item clauses and prefixes."""
    boundaries = [0]
    for previous, current in zip(items, items[1:]):
        separators = [i for i in range(previous["end"], current["start"]) if normalize(tokens[i]) in {"and", "then", ",", ";"}]
        prefixes = [entry["start"] for entry in labeled if entry["field"] in {"NUMBER", "SIZE"} and previous["end"] <= entry["start"] < current["start"]]
        prefixes.extend(index for index in range(previous["end"], current["start"]) if normalize(tokens[index]) in COUNT_WORDS or tokens[index].isdigit())
        sizes = [size for item in current["options"] for size in item["sizes"]]
        prefixes.extend(previous["end"] + entry["start"] for entry in Menu.matches(tokens[previous["end"]:current["start"]], sizes))
        boundaries.append(separators[-1] + 1 if separators else min(prefixes, default=current["start"]))
    return list(zip(boundaries, [*boundaries[1:], len(tokens)]))


def details(tokens, labeled, start, end, anchor, item):
    """Recover menu-supported detail spans."""
    recovered = []
    for field, dimension in DIMENSIONS.items():
        for match in Menu.matches(tokens[start:end], item.get(dimension, [])):
            entry = span(tokens, field, start + match["start"], start + match["end"])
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


def structure_order(tokens, tags, menu):
    """Group labels and validate menu choices."""
    if len(tokens) != len(tags) or any(tag not in LABELS for tag in tags):
        raise ValueError("Order tokens and shared labels must match")
    tokens, tags, problems = repair_utterance(tokens, tags, menu)
    labeled = [span(tokens, field, start, end) for field, start, end in entities(tags)]
    items = anchors(tokens, labeled, menu)
    issues, lines = list(problems), []

    def issue(code, line=None, **values):
        entry = {"code": code, **({"line": line} if line is not None else {}), **values}
        if entry not in issues:
            issues.append(entry)

    if not items:
        issue("no_items_recognized", text=" ".join(tokens))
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

    for number, (anchor, (start, end)) in enumerate(zip(items, windows(tokens, items, labeled)), 1):
        candidates = anchor["options"]
        requested = " ".join(tokens[anchor["start"]:anchor["end"]])
        item = candidates[0] if len(candidates) == 1 else {}
        line = {"menu_item_id": item.get("id"), "quantity": 1, "size": item.get("default_size"), "customizations": []}
        prefix = [normalize(word) for word in tokens[items[number - 2]["end"] if number > 1 else 0:anchor["start"]]]
        conjunction = max((i for i, word in enumerate(prefix) if word in {"and", "also", "plus", "then"}), default=-1)
        prefix = " ".join(prefix[conjunction + 1:])
        if re.search(r"\b(?:don't|dont|won't|wont|wouldn't|wouldnt|not|never) (?:want|need|order|include|add|have)\b", prefix):
            issue("negated_item_request", number)
        if not item:
            line["requested_item"] = requested
            issue("ambiguous_item" if candidates else "unknown_item", number, text=requested, candidates=[option["id"] for option in candidates] or menu.suggestions(requested))
        elif not item.get("available", True):
            issue("unavailable_item", number, item_id=item["id"])
        found = details(tokens, labeled, start, end, anchor, item)
        for index, entry in enumerate(found):
            if any(other["field"] != entry["field"] and overlap(entry, other) for other in found[index + 1:]):
                issue("ambiguous_detail", number, text=entry["text"])
        handled = set(range(anchor["start"], anchor["end"]))
        modifiers = [entry for entry in found if entry["field"] in {"MODIFIER", "NOT_MODIFIER"}]
        counts = [entry for entry in found if entry["field"] == "NUMBER"]
        used_modifiers = set()
        for entry in found:
            handled.update(range(entry["start"], entry["end"]))
        if counts:
            valid_position = counts[0]["end"] <= anchor["start"] or all(normalize(word) in {"x", "times", "quantity", "of"} for word in tokens[anchor["end"]:counts[0]["start"]])
            try:
                line["quantity"] = quantity(counts[0]["text"])
                signed_negative = counts[0]["start"] > start and tokens[counts[0]["start"] - 1] in {"-", "−"}
                if line["quantity"] <= 0 or len(counts) != 1 or not valid_position or signed_negative:
                    raise ValueError("Ambiguous quantity")
            except ValueError:
                line["quantity"] = None
                issue("invalid_quantity", number, text=" ".join(entry["text"] for entry in counts))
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
        if item.get("sizes") and line["size"] is None and not any(entry["field"] == "SIZE" for entry in found):
            issue("missing_size", number, choices=[size["id"] for size in item["sizes"]])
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
                issue("unsupported_customization", number, text=entry["text"])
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
            if not targets and (word in NEGATIVE or number == len(items)):
                issue("incomplete_customization", number, text=tokens[index])
        trailing = [index for index in range(start, end) if any(character.isalnum() for character in tokens[index])]
        if end == len(tokens) and trailing and trailing[-1] not in handled and normalize(tokens[trailing[-1]]) in {"and", "or", "then"}:
            issue("incomplete_request", number)
        unknown = [tokens[index] for index in range(start, end) if index not in handled and normalize(tokens[index]) not in FILLER and any(character.isalnum() for character in tokens[index])]
        if unknown:
            issue("unrecognized_text", number, text=" ".join(unknown))
        variant = {key: value for key, value in line.items() if key != "quantity"}
        if item and any({key: value for key, value in previous.items() if key != "quantity"} == variant for previous in lines):
            previous = items[number - 2]
            between = {normalize(word) for word in tokens[previous["end"]:anchor["start"]]}
            if not between & {"and", "also", "plus", "another", "add", "additional", "then"}:
                issue("ambiguous_repeated_item", number)
        lines.append(line)
    return {"menu_id": menu.id, "lines": lines, "needs_clarification": bool(issues), "issues": issues}
