"""Tokenization and CRF features."""

import re

TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
FILLERS = {"uh", "um", "uhm", "umm", "ah", "ahh", "hmm", "erm"}


def tokenize(text):
    """Split text into tokens."""
    return [match.group() for match in TOKEN.finditer(text)]


def normalize(token):
    """Normalize case and apostrophes."""
    return token.lower().replace("’", "'")


def entities(tags):
    """Read BIO entity spans."""
    result = []
    field, start = None, None
    for index, tag in enumerate([*tags, "O"]):
        prefix, _, kind = tag.partition("-")
        continuing = prefix == "I" and kind == field
        if field is not None and not continuing:
            result.append((field, start, index))
            field, start = None, None
        if prefix in {"B", "I"} and field is None:
            field, start = kind, index
    return result


def legacy_features(tokens):
    """Build the original word features."""
    result = []
    for i, word in enumerate(tokens):
        lower = normalize(word)
        row = {
            "bias": 1.0,
            "word": lower,
            "suffix2": lower[-2:],
            "suffix3": lower[-3:],
            "digit": word.isdigit(),
            "title": word.istitle(),
            "upper": word.isupper(),
            "BOS": i == 0,
            "EOS": i == len(tokens) - 1,
        }
        for distance in (-2, -1, 1, 2):
            if 0 <= i + distance < len(tokens):
                row[f"context{distance}"] = normalize(tokens[i + distance])
        result.append(row)
    return result


def stem(token):
    """Normalize common food plurals."""
    word = normalize(token)
    if word in {"pies", "cookies", "brownies"}:
        return word[:-1]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "oes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def build_lexicon_counts(rows):
    """Count training phrases by field."""
    phrases = {}
    for row in rows:
        for field, start, end in entities(row["tags"]):
            field = field.removeprefix("NOT_")
            phrase = " ".join(stem(word) for word in row["tokens"][start:end])
            fields = phrases.setdefault(phrase, {})
            fields[field] = fields.get(field, 0) + 1
    return {phrase: dict(sorted(fields.items())) for phrase, fields in sorted(phrases.items())}


def build_lexicon(rows):
    """Collect entity phrases from training."""
    return {phrase: sorted(fields) for phrase, fields in build_lexicon_counts(rows).items()}


class FeatureExtractor:
    """Build phrase and context features."""

    def __init__(self, lexicon=None, version=3, counts=None):
        """Index the saved training vocabulary."""
        self.version = version
        self.counts = counts or {}
        self.heads = {phrase for phrase, fields in (lexicon or {}).items() if fields == ["ITEM"] and len(phrase.split()) == 1}
        self.trie = {}
        for phrase, fields in (lexicon or {}).items():
            node = self.trie
            for word in phrase.split():
                node = node.setdefault(word, {})
            node[None] = fields

    def __call__(self, tokens):
        """Extract features for each token."""
        rows = legacy_features(tokens)
        if self.version == 1:
            return rows
        words = [normalize(word) for word in tokens]
        stems = [stem(word) for word in tokens]
        classes = [set() for _ in tokens]
        starts = [set() for _ in tokens]
        longest = [[] for _ in tokens]
        lengths = [0] * len(tokens)
        for start in range(len(tokens)):
            node = self.trie
            end = start
            while end < len(tokens) and stems[end] in node:
                node = node[stems[end]]
                end += 1
                fields = node.get(None, ())
                if fields and self.version >= 3:
                    phrase = " ".join(stems[start:end])
                    counts = self.counts.get(phrase, {field: 1 for field in fields})
                    for index in range(start, end):
                        if end - start > lengths[index]:
                            longest[index] = []
                            lengths[index] = end - start
                        if end - start == lengths[index]:
                            longest[index].append((start, end, counts))
                for field in fields:
                    starts[start].add(field)
                    for index in range(start, end):
                        classes[index].add(field)
                        position = "start" if index == start else "inside"
                        rows[index][f"phrase:{field}:{position}:{end - start}"] = True
                        if index == end - 1:
                            rows[index][f"phrase:{field}:end"] = True
        cues = {"no", "not", "without", "hold", "avoid", "skip", "remove", "except", "dont", "don't"}
        head_positions = [index for index, word in enumerate(stems) if word in self.heads]
        content_positions = [i for i, word in enumerate(words) if word not in FILLERS]
        last_cue = None
        for index, row in enumerate(rows):
            word = words[index]
            row["stem"] = stems[index]
            row["punctuation"] = not any(character.isalnum() for character in word)
            row["has_digit"] = any(character.isdigit() for character in word)
            if self.version >= 4:
                row["filler"] = word in FILLERS
                before = [position for position in content_positions if position < index][-2:]
                after = [position for position in content_positions if position > index][:2]
                for direction, positions in ((-1, reversed(before)), (1, after)):
                    for distance, position in enumerate(positions, 1):
                        row[f"content{direction * distance}"] = stems[position]
            for distance in (-3, -2, -1, 0, 1, 2, 3):
                neighbor = index + distance
                if 0 <= neighbor < len(tokens):
                    row[f"stem{distance}"] = stems[neighbor]
                    for field in classes[neighbor]:
                        row[f"class{distance}:{field}"] = True
            for left, right in ((-2, -1), (-1, 0), (0, 1), (1, 2)):
                if index + left >= 0 and index + right < len(tokens):
                    row[f"pair{left},{right}"] = "|".join(words[index + left:index + right + 1])
            for distance in (1, 2, 3, 4, 5):
                if index + distance < len(tokens):
                    for field in starts[index + distance]:
                        row[f"ahead{distance}:{field}"] = True
            if last_cue is not None and index - last_cue <= 7:
                row["negation_cue"] = words[last_cue]
                row["negation_distance"] = str(index - last_cue)
            if self.version >= 3:
                known_fields = {field for _, _, counts in longest[index] for field in counts}
                for begin, end, counts in longest[index]:
                    total = sum(counts.values())
                    for field, count in counts.items():
                        row[f"field_prior:{field}"] = max(row.get(f"field_prior:{field}", 0), count / total)
                        row[f"longest:{field}:{'B' if index == begin else 'I'}"] = True
                if len(known_fields) == 1:
                    row[f"unambiguous:{next(iter(known_fields))}"] = True
                nearby = [position for position in head_positions if abs(position - index) <= 10]
                if nearby:
                    head = min(nearby, key=lambda position: (abs(position - index), position))
                    direction = "before" if index < head else "after" if index > head else "at"
                    row["item_head"] = stems[head]
                    row["head_position"] = direction
                    row["head_word"] = f"{stems[index]}|{stems[head]}"
                    for field in classes[index]:
                        row[f"field_head:{field}:{stems[head]}"] = True
                        row[f"field_position:{field}:{direction}"] = True
                if last_cue is not None and index - last_cue <= 10:
                    intervening = [position for position in range(last_cue + 1, index) if "MODIFIER" in starts[position]]
                    for field in classes[index]:
                        if field == "MODIFIER":
                            beginnings = [begin for begin, _, counts in longest[index] if "MODIFIER" in counts]
                            allowed = {"the", "any"} | (FILLERS if self.version >= 4 else set())
                            negated = any(begin > last_cue and all(word in allowed for word in words[last_cue + 1:begin]) for begin in beginnings)
                        else:
                            negated = not intervening
                        row[f"field_negated:{field}"] = negated
                if self.version >= 4:
                    for begin, _, counts in longest[index]:
                        for field in counts:
                            polarity = "negative" if row.get(f"field_negated:{field}", False) else "positive"
                            position = "B" if index == begin else "I"
                            row[f"phrase_polarity:{field}:{position}:{polarity}"] = True
            if word in cues:
                last_cue = index
            elif word in {".", "!", "?", ";", "but", "with", "add"}:
                last_cue = None
        return rows


def features(tokens):
    """Build features without a phrase lexicon."""
    return FeatureExtractor()(tokens)
