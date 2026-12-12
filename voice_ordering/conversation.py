"""Separate conversational remarks and preserve order context."""

import re

from .menu import Menu
from .text import normalize, tokenize

POLITE = (
    r"(?:hello|hi|hey)(?: there)?", r"good (?:morning|afternoon|evening)",
    r"how (?:are you|are you doing|you doing)(?: today)?", r"how's it going",
    r"(?:i'm |doing )(?:good|great|excellent)(?: thanks)?", r"(?:good|great|excellent) thanks",
    r"thank you(?: so much)?(?: for (?:asking|your help))?", r"thanks(?: so much)?",
    r"have a (?:nice|good|great) (?:day|night|evening)", r"(?:good)?bye",
    r"(?:that|it) (?:sounds|would be) (?:good|nice|great|amazing)",
    r"(?:that's|that is|that'll be|that will be) (?:it|all|fine|good|correct)",
    r"(?:yes|yeah) exactly", r"if you don't mind", r"if (?:it's|it is) possible",
    r"(?:wait )?let me (?:find it|check the menu|look at the menu|see)(?: for a (?:sec|second))?",
    r"(?:oh )?you know what", r"(?:oh|mmm+|mm+|ohh+|yes)",
)
CONTEXT = (
    r"(?:i|we) (?:have|got|only have) (?:only )?(?:\d+|one|two|three|four|five|ten|twenty|fifty|hundred)(?: \w+)? (?:dollars?|bucks?|cash|coins?)",
    r"(?:let me |i(?:'ll| will) )?check my wallet(?: for a (?:sec|second))?",
    r"(?:i |we )?(?:got|have|left|forgot|don't have|do not have) (?:my |our |some |any |a )?(?:wallet|cash|coins?|cards?)(?: at home|on me|on us|right now|for me)*(?: for a (?:sec|second))?",
    r"(?:can|could|may) i pay\b", r"(?:i'll|i will|we'll|we will) pay\b",
    r"(?:with |by )?(?:cash|credit card|debit card|card|apple pay|google pay)(?: please)?",
    r"(?:my|our) car (?:is|sounds) (?:kind of |very |really )?loud",
    r"(?:we're|we are|i'm|i am) (?:just )?about to drive\b",
    r"(?:we|i) (?:got|have) a big drive ahead",
)
QUESTION = r"(?:what(?:'s| is| are| do| kind| about)|which|how's|how is|is it good|do you (?:(?:guys|also|maybe) )*have|what does)\b"
REQUEST = r"(?:can|could|may) (?:i|we) (?:please )?(?:have|get|order)|(?:i|we)(?:'d| would| will|'ll)? (?:also )?(?:like|want|need|get|have|take)|let(?:'s| us) (?:get|have)|make it|without|no make|actually"
REFERENCE_REPLY = r"(?:i'll|i will|i'd|i would|we'll|we will) (?:have|take|get|like) (?:one of )?(?:that|those|it|them)(?: please)?"


def prepare_turn(tokens, tags, menu):
    """Remove explicit social/payment spans while retaining uncertain content."""
    rows = [(index, normalize(word)) for index, word in enumerate(tokens) if any(c.isalnum() for c in word)]
    text = " ".join(word for _, word in rows)
    offsets, position = [], 0
    for index, word in rows:
        offsets.append((position, position + len(word), index))
        position += len(word) + 1
    removed, ignored, questions = set(), [], []
    protected = {index for match in Menu.matches(tokens, menu.items) for index in range(match["start"], match["end"])}

    def discard(start, end, reason):
        indices = [index for begin, finish, index in offsets if begin >= start and finish <= end]
        if not indices or protected.intersection(indices):
            return
        removed.update(range(indices[0], indices[-1] + 1))
        ignored.append({"text": " ".join(tokens[indices[0]:indices[-1] + 1]), "reason": reason})

    for pattern in POLITE:
        for match in re.finditer(r"\b(?:" + pattern + r")\b", text):
            discard(match.start(), match.end(), "social")
    for match in re.finditer(r"\bm+h+m+\b", text):
        discard(match.start(), match.end(), "acknowledgment")
    for match in re.finditer(r"\b(?:i'm|i am|we're|we are) going to (?=(?:need|want|order|have|get|take)\b)", text):
        discard(match.start(), match.end(), "request_lead_in")
    lead = re.match(r"(?:it's|it is|this is) (?:a|an|our|the) ", text)
    if lead:
        following = next((index for begin, _, index in offsets if begin >= lead.end()), None)
        if following in protected:
            discard(lead.start(), lead.end(), "item_lead_in")
    for pattern in (r"\b(?:is |are )?what (?:i|we) (?:want|need|would like)\s*$",
                    r"\bfor (?:my|our) (?:friends?|wife|husband|partners?|family|kids|children)\s*$"):
        match = re.search(pattern, text)
        if match and protected:
            discard(match.start(), match.end(), "request_context")
    if len(offsets) > 1 and rows[0][1] in {"great", "perfect", "wonderful"} and rows[1][0] in protected:
        discard(*offsets[0][:2], "social")
    for match in re.finditer(r"\b(?:customize|option) (?:that|it) (?=with\b)", text):
        if any(index in protected and finish <= match.start() for _, finish, index in offsets):
            discard(match.start(), match.end() - 1, "customization_lead_in")
    payment_context = set()
    for pattern in CONTEXT:
        for match in re.finditer(r"\b(?:" + pattern + r")\b", text):
            stop = match.end()
            begin_context = match.start()
            preceding = [(begin, word) for (begin, finish, _), (_, word) in zip(offsets, rows) if finish < match.start()]
            if preceding and preceding[-1][1] == "sorry":
                begin_context = preceding[-1][0]
            first = next(index for begin, finish, index in offsets if begin <= match.start() < finish)
            boundaries = [index for index in range(first, len(tokens)) if tokens[index] in {".", "?", "!", ";"}]
            boundary = min(boundaries, default=len(tokens))
            tail = [(begin, index) for begin, _, index in offsets if begin >= match.end() and index < boundary]
            for begin, index in tail:
                request = re.match(REQUEST, text[begin:])
                if normalize(tokens[index]) in {"actually", "sorry"} and not any(original > index and original < boundary for _, _, original in offsets):
                    request = None
                if index in protected or tags[index].endswith(("ITEM", "TOPPING", "STYLE")) or request or normalize(tokens[index]) in {"and", "but", "also", "then", "without", "except"}:
                    break
                stop = next(finish for start, finish, original in offsets if original == index)
            discard(begin_context, stop, "payment_or_context")
            if first in removed and re.search(r"\b(?:pay|cash|wallet|card|coins?)\b", text[match.start():stop]):
                payment_context.add(first)
    for start in [0, *(i + 1 for i, word in enumerate(tokens) if word in {".", "?", "!", ";"})]:
        end = next((i for i in range(start, len(tokens)) if tokens[i] in {".", "?", "!", ";"}), len(tokens))
        clause = " ".join(normalize(word) for word in tokens[start:end])
        lead = re.sub(r"^(?:(?:um|uh|yes|yeah|okay|well|oh|so)\s*[, ]\s*)*", "", clause).strip(" ,")
        if payment_context.intersection(range(start, end)):
            remaining = [i for i in range(start, end) if i not in removed and any(c.isalnum() for c in tokens[i])]
            if remaining and not protected.intersection(remaining) and all(
                normalize(tokens[i]) in {"or", "and", "alright", "okay", "then", "so"} for i in remaining
            ):
                removed.update(remaining)
                ignored.append({"text": " ".join(tokens[i] for i in remaining), "reason": "payment_lead_in"})
        historical = re.match(r"(?:i|we|they|my (?:friend|family|wife|husband|kids)) (?:ate|had|ordered)\b", lead)
        if historical and re.search(r"\b(?:yesterday|last night|last week|earlier)\b", lead) and not re.search(r"allerg|intoler|reaction|gluten|celiac|coeliac|cannot|can't|without|\bno\b", lead):
            request = re.search(REQUEST, clause)
            stop = start + len(clause[:request.start()].split()) if request else end
            removed.update(range(start, stop))
            ignored.append({"text": " ".join(tokens[start:stop]), "reason": "past_food_mention"})
        today = re.match(r"today (?=(?:i|we)(?:'d|'ll| would| will)? (?:like|want|get|have))", lead)
        if today:
            index = next((i for i in range(start, end) if normalize(tokens[i]) == "today"), None)
            if index is not None:
                removed.add(index)
        payment = re.match(r"(?:(?:can|could|may) i pay|(?:i'll|i will|we'll|we will) pay)\b", lead)
        if payment:
            tail = lead[payment.end():]
            if not re.search(REQUEST, tail) and not re.search(r"\b(?:and|also|then) (?:a|an|one|two|three|\d+)\b", tail):
                removed.update(range(start, end))
                ignored.append({"text": " ".join(tokens[start:end]), "reason": "payment"})
                continue
        if re.fullmatch(r"(?:perfect|great|nice|wonderful|sounds good|that's correct|it's possible|yes i do|yes please)", lead):
            if not protected.intersection(range(start, end)):
                removed.update(range(start, end))
                ignored.append({"text": " ".join(tokens[start:end]), "reason": "social"})
        if re.search(r"\b(?:look at|read|check) the menu\b", clause) and not re.search(REQUEST, clause) and not protected.intersection(range(start, end)):
            questions.append(" ".join(tokens[start:end]))
            removed.update(range(start, end))
            continue
        query = re.search(QUESTION, clause)
        if query:
            begin = start + len(clause[:query.start()].split())
            if begin not in removed and not re.search(REQUEST, clause[query.start():]):
                questions.append(" ".join(tokens[begin:end]))
                while begin > start and normalize(tokens[begin - 1]) in {"and", "but", "then", "also", ","}:
                    begin -= 1
                removed.update(range(begin, end))
    kept = [(word, tag) for i, (word, tag) in enumerate(zip(tokens, tags)) if i not in removed]
    meaningful = [normalize(word) for word, _ in kept if any(c.isalnum() for c in word)]
    social_only = bool(rows) and all(word in {"okay", "ok", "yeah", "yep", "alright", "right", "sure", "please", "uh", "um", "ah", "so", "well", "oh", "yes", "no", "sorry", "and"} for word in meaningful)
    intent = "menu_question" if questions and not meaningful else "context" if social_only else "order"
    if not kept and rows:
        intent = "menu_question" if questions else "context"
    answers = []
    for question in questions:
        matched = {item["id"]: item for match in Menu.matches(tokenize(question), menu.items) for item in match["options"]}
        available = [item["name"] for item in matched.values() if item.get("available", True)]
        message = "Available matches: " + ", ".join(available) if available else "Please choose an available item from this menu."
        answers.append({"question": question, "item_ids": list(matched), "message": message})
    return ([word for word, _ in kept], [tag for _, tag in kept],
            {"intent": intent, "ignored_spans": ignored, "menu_questions": questions, "responses": answers})


class OrderSession:
    """Keep an order across additions, corrections and clarification replies."""

    def __init__(self, menu, state=None):
        """Restore one menu's dialogue state."""
        self.menu = menu
        state = state or {}
        if state.get("menu_id", menu.id) != menu.id:
            raise ValueError("Session belongs to a different menu")
        self.utterance = state.get("utterance", "")
        if not isinstance(self.utterance, str):
            raise ValueError("Invalid session utterance")
        self.offered_items = state.get("offered_items", [])
        if not isinstance(self.offered_items, list) or any(not isinstance(key, str) or key not in menu.by_id for key in self.offered_items):
            raise ValueError("Invalid session menu choices")

    def state(self):
        """Serialize the current order context."""
        return {"menu_id": self.menu.id, "utterance": self.utterance, "offered_items": self.offered_items}

    def process(self, text, tagger):
        """Apply a turn while keeping context-only remarks out of the cart."""
        from .orders import FILLER, NAMED_SIZE, REPAIRS, SERVING_NOTES, bind_named_size, context, quantity, structure_order

        def parse(value):
            words = tokenize(value)
            return structure_order(words, tagger.tag(words) if words else [], self.menu, tagger)

        turn = parse(text)
        previous = parse(self.utterance) if self.utterance else None
        if normalize(text).strip(" .!?") in {*REPAIRS["reset"], "cancel order"}:
            self.utterance = ""
            self.offered_items = []
            return {"menu_id": self.menu.id, "lines": [], "issues": [], "clarifications": [],
                    "needs_clarification": False, "intent": "cancel", "status": "cancelled", "notes": []}
        if previous and len(previous["clarifications"]) == 1 and previous["clarifications"][0]["field"] == "confirm_item":
            reply = " ".join(normalize(word) for word in tokenize(text) if any(c.isalnum() for c in word))
            if reply in {"yes", "yes please", "yeah", "yep", "correct", "that is correct"}:
                result = parse(previous["clarifications"][0]["confirmed_text"])
                self.utterance = result["order_text"]
                return {**result, "turn_intent": "clarification_reply"}
            if reply in {"no", "nope", "no thanks", "no thank you"}:
                self.utterance = ""
                self.offered_items = []
                return {**turn, "lines": [], "notes": [], "item_spans": [], "order_text": "",
                        "intent": "clarification_reply", "status": "needs_context",
                        "needs_clarification": True, "issues": [{"code": "item_rejected"}],
                        "clarifications": [{"line": None, "field": "item", "choices": [],
                                            "question": "Which item would you like instead?"}]}
        if previous and previous["lines"] and Menu.resolve(text, SERVING_NOTES):
            result = parse(self.utterance + " . " + text)
            self.utterance = result["order_text"]
            return result
        if turn["intent"] in {"context", "menu_question"}:
            if turn["intent"] == "menu_question":
                self.offered_items = list(dict.fromkeys(key for reply in turn["responses"] for key in reply["item_ids"]
                                                        if self.menu.by_id[key].get("available", True)))
            return {**(previous or turn), "turn_intent": turn["intent"], "ignored_spans": turn["ignored_spans"],
                    "menu_questions": turn["menu_questions"], "responses": turn["responses"]}
        if re.fullmatch(REFERENCE_REPLY, normalize(text).strip(" .!?")):
            if len(self.offered_items) == 1:
                prefix = "and " if previous and previous["lines"] else ""
                text = prefix + "one " + self.menu.by_id[self.offered_items[0]]["name"]
                turn = parse(text)
            elif len(self.offered_items) > 1:
                return {**(previous or turn), "status": "needs_context", "needs_clarification": True,
                        "turn_intent": "clarification_reply",
                        "clarifications": [{"line": None, "field": "item", "choices": self.offered_items,
                                            "question": "Which of those items would you like?"}]}
            elif previous:
                return {**previous, "turn_intent": "confirmation"}
        self.offered_items = list(dict.fromkeys(key for reply in turn["responses"] for key in reply["item_ids"]
                                                if self.menu.by_id[key].get("available", True)))

        size_reply = re.fullmatch(NAMED_SIZE, normalize(text).strip())
        if previous and size_reply:
            words = tokenize(self.utterance + " . " + text)
            bound, _ = bind_named_size(words, tagger.tag(words), self.menu)
            if bound != words:
                result = parse(" ".join(bound))
                self.utterance = result["order_text"]
                return {**result, "turn_intent": "clarification_reply"}
        if previous and (previous["clarifications"] or size_reply):
            named = re.fullmatch(r"(.+?)\s+for (?:the |my )?(.+?)[.!?]*", text.strip(), re.IGNORECASE)
            if named and not re.search(REQUEST, normalize(named[1])) and not Menu.matches(tokenize(named[1]), self.menu.items):
                candidates = {item["id"] for item in Menu.resolve(named[2], self.menu.items)}
                targets = [line for line in previous["lines"] if line["menu_item_id"] in candidates]
                if len(targets) == 1:
                    item = self.menu.by_id[targets[0]["menu_item_id"]]
                    text = f"change {item['name']} to {named[1]}"
                    turn = parse(text)
                    size_reply = None
        if previous and size_reply:
            return {**previous, "status": "needs_context", "needs_clarification": True,
                    "turn_intent": "clarification_reply", "reply_unresolved": text,
                    "clarifications": [{"line": None, "field": "item", "choices": [],
                                        "question": f"Which order line should be {size_reply['size']}?"}]}
        additive = re.match(r"(?:and|add|also|another|plus)\b", normalize(text))
        reply_words = tokenize(text)

        def positive_matches(choices):
            return [match for match in Menu.matches(reply_words, choices) if not context(reply_words, 0, match["start"], [])[0]]

        if previous and not additive:
            selected = []
            incoming_ids = {item["id"] for match in positive_matches(self.menu.items) for item in match["options"]}
            for question in previous["clarifications"]:
                if question.get("line") is None or (question["field"] != "item" and not question.get("selects_item")):
                    continue
                choices = [self.menu.by_id[key] for key in question["choices"]] if question["choices"] else self.menu.items
                aliases = [{**item, "aliases": [*item.get("aliases", []), *re.findall(r"\(([^()]+)\)$", item["name"])]} for item in choices]
                matches = positive_matches(aliases)
                ids = {option["id"] for match in matches for option in match["options"]}
                ids.update(incoming_ids.intersection(item["id"] for item in choices))
                if len(ids) == 1:
                    selected.append((question, ids.pop(), matches))
            if len(selected) == 1:
                question, identity, matches = selected[0]
                words = tokenize(self.utterance)
                begin, end = previous["item_spans"][question["line"] - 1]
                words[begin:end] = tokenize(self.menu.by_id[identity]["name"])
                covered = {i for match in [*matches, *positive_matches(self.menu.items)] for i in range(match["start"], match["end"])}
                extra = any(i not in covered and normalize(word) not in FILLER and any(c.isalnum() for c in word) for i, word in enumerate(reply_words))
                revised = " ".join(words) + (f" change {self.menu.by_id[identity]['name']} to {text}" if extra else "")
                result = parse(revised)
                self.utterance = result["order_text"]
                return {**result, "turn_intent": "clarification_reply"}
        correction = re.match(r"(?:actually|sorry|change|make (?:it|that)|no make|instead|scratch|cancel|remove|start over|with|without|no)\b", normalize(text))
        if previous and previous["clarifications"] and not turn["lines"] and not correction:
            matches = []
            for question in previous["clarifications"]:
                choices = [{"id": value, "name": question.get("choice_labels", {}).get(value, value.replace("_", " "))} for value in question["choices"]]
                try:
                    count_reply = quantity(text) > 0 and not text.lstrip().startswith("-")
                except ValueError:
                    count_reply = False
                if positive_matches(choices) or question["field"] == "quantity" and count_reply:
                    matches.append(question)
            target_lines = {question["line"] for question in matches}
            if len(target_lines) == 1 and None not in target_lines:
                question = matches[0]
                lines = previous["lines"]
                item = self.menu.by_id.get(lines[question["line"] - 1]["menu_item_id"])
                others = [line for line in lines if line is not lines[question["line"] - 1]]
                if item and all(line.get("menu_item_id") != item["id"] for line in others):
                    addition = f" change {item['name']} to {text}"
                    self.utterance += addition
                    result = parse(self.utterance)
                    self.utterance = result["order_text"]
                    return result
            return {**previous, "turn_intent": "clarification_reply", "reply_unresolved": text}
        if previous and (re.match(r"(?:with|without|no)\b", normalize(text)) or turn["status"] == "needs_context" and len(previous["lines"]) == 1):
            text = "make it " + text
            correction = True
        if previous and not previous["lines"] and turn["lines"] and not additive:
            self.utterance = ""
        self.utterance = self.utterance + (" . " if correction else " and ") + text if self.utterance else text
        result = parse(self.utterance)
        self.utterance = result["order_text"]
        return result
