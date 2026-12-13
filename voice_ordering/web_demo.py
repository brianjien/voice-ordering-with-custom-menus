"""Run the local browser demo for Whisper, BERT, and CRF ordering."""

import argparse
import json
import logging
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from difflib import SequenceMatcher
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from av.error import FFmpegError

from .__main__ import load_tagger
from .menu import Menu, phrase_key
from .speech import WhisperTranscriber
from .conversation import OrderSession
from .orders import COUNT_WORDS, structure_order, windows
from .text import tokenize

MAX_AUDIO_BYTES = 10 * 1024 * 1024


def menu_label(menu_id):
    if menu_id == "mcdonalds-us-sample":
        return "McDonald’s sample menu"
    return menu_id.removesuffix("-demo").removesuffix("-sample").replace("-", " ").replace("_", " ").title()


def model_ready(backend, path):
    if backend == "bert":
        return (path / "config.json").is_file() and any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"))
    return (
        path.is_file()
        and path.with_suffix(".features.json").is_file()
        and find_spec("pycrfsuite") is not None
        and find_spec("sklearn_crfsuite") is not None
    )


def process_demo_turn(menu, state, text, tagger, edit_line=None):
    """Replace a clarified line or apply an explicit addition."""
    text = text.replace("’", "'")
    session = OrderSession(menu, state)
    def parse(value):
        words = tokenize(value)
        return structure_order(words, tagger.tag(words) if words else [], menu, tagger)
    previous = parse(session.utterance) if session.utterance else None
    def clauses():
        words = tokenize(previous["order_text"])
        anchors = [{"start": start, "end": end, "options": [menu.by_id[line["menu_item_id"]]] if line["menu_item_id"] in menu.by_id else []}
                   for (start, end), line in zip(previous["item_spans"], previous["lines"])]
        result = []
        for start, end in windows(words, anchors, []):
            chunk = words[start:end]
            while chunk and chunk[-1].lower() in {"and", "then", "also", "plus", ",", ";", "."}:
                chunk = chunk[:-1]
            while chunk and chunk[0].lower() in {"and", "then", "also", "plus", ",", ";", "."}:
                chunk = chunk[1:]
            result.append(re.sub(r"^(?:add|remove|delete)\s+", "", " ".join(chunk), flags=re.I))
        return result

    def target_line(target):
        if not previous or not previous["lines"]:
            raise ValueError("There is no matching item in this order.")
        target = re.sub(r"^(?:the|my)\s+", "", target.strip(" .!?"), flags=re.I)
        numbered = re.fullmatch(r"(?:item|line)\s*(\d+)", target, re.I)
        ordinal = {"first": 1, "second": 2, "third": 3, "fourth": 4, "last": len(previous["lines"])}
        word = re.sub(r"\s+(?:item|one)$", "", target.lower())
        number = int(numbered[1]) if numbered else ordinal.get(word)
        if number is not None:
            if not 1 <= number <= len(previous["lines"]):
                raise ValueError("Choose an existing item number.")
            return number
        if target.lower() in {"it", "that", "this", "that item"}:
            if edit_line is not None:
                return edit_line
            if len(previous["lines"]) == 1:
                return 1
        ids = {item["id"] for match in menu.match_items(tokenize(target)) for item in match["options"]}
        matches = [i for i, line in enumerate(previous["lines"], 1)
                   if line["menu_item_id"] in ids or phrase_key(line.get("requested_item", "")) == phrase_key(target)]
        if len(matches) != 1:
            raise ValueError("Name one item in your order or use its item number, such as 'remove item 2'.")
        return matches[0]

    commands = re.split(r"(?:\s+(?:and|then)\s+|[.!?;,]\s*)(?=(?:(?:and|then|also)\s+)*(?:add|remove|delete|drop|take off)\b)", text.strip(), flags=re.I)
    if len(commands) > 1:
        current = state
        for index, command in enumerate(commands):
            command = re.sub(r"^(?:(?:and|then|also)\s+)+", "", command, flags=re.I)
            result = process_demo_turn(menu, current, command, tagger, edit_line if index == 0 else None)
            if result.get("reply_unresolved"):
                raise ValueError("Please clarify the first change before adding another item. Your order was kept.")
            current = result["state"]
        result["turn_intent"] = "cart_changes"
        return result

    finish = re.fullmatch(r"(?:nothing(?: else)?|no(?: thanks| thank you| changes)?|that(?:'s| is) (?:all|it|my order)|(?:this|that) is my order|done|finish|that's everything)[.!?]*", text.strip(), re.I)
    explain = re.search(r"\bwhy\b.*\b(?:ask|asking|question|clarif)", text, re.I)
    if previous and any(q["field"] == "confirm_item" for q in previous["clarifications"]) and text.strip(" .!?").lower() in {"yes", "no", "no thanks", "no thank you"}:
        finish = None
    if previous and (finish or explain):
        chunks = clauses()
        if finish:
            chunks = [re.sub(r"^(?:add|remove)\s+|\s+(?:add|remove|with|without)$", "", chunk, flags=re.I) for chunk in chunks]
        session.utterance = " and ".join(chunks) if chunks else session.utterance
        result = parse(session.utterance)
        if explain:
            message = "I ask when a menu choice is missing or a request does not match the menu. " + " ".join(q["question"] for q in result["clarifications"])
        elif result["needs_clarification"]:
            message = "I still need the choices below before the order is complete. Remove or replace any item not on the menu."
        else:
            message = "Your order is complete."
            result["status"] = "confirmed"
        result.setdefault("responses", []).append({"message": message})
        return {**result, "state": session.state(), "turn_intent": "confirmation" if finish else "explanation"}
    if previous and re.fullmatch(r"(?:this|that|it)[.!?]*", text.strip(), re.I):
        previous.setdefault("responses", []).append({"message": "Please name the choice or item you mean, or use Fix item."})
        return {**previous, "state": session.state(), "turn_intent": "clarification_reply"}
    addition = re.match(r"^(?:please )?(?:add|also add|can (?:i|you) add|and|also|another|plus)\s+(.+?)[.!?]*$", text.strip(), re.I)
    if addition:
        added = parse(addition[1])
        if not added["lines"] and not menu.match_items(tokenize(addition[1])):
            raise ValueError("Not on this menu. Choose a listed item to add.")
        session.utterance = " and ".join([*(clauses() if previous and previous["lines"] else []), addition[1]])
        result = parse(session.utterance)
        return {**result, "state": session.state(), "turn_intent": "addition"}

    if previous and previous["lines"]:
        parts = [part for part in re.split(r"\s+(?:and|then)\s+|,\s*", text.strip(" .!?"), flags=re.I) if part.strip()]
        size_pattern = r"extra large|small|medium|large"
        edits = []
        for part in parts:
            part = re.sub(r"^(?:(?:can|could) you (?:please )?|please )", "", part, flags=re.I)
            match = re.fullmatch(r"(?:(?:make|change|set)\s+)?(?:the |my )?(.+?)\s+(?:(?:to|a|an|size)\s+)*(" + size_pattern + r")(?: please)?", part, re.I)
            reverse = re.fullmatch(r"(" + size_pattern + r") for (?:the |my )?(.+?)(?: please)?", part, re.I)
            if reverse:
                target, size = reverse[2], reverse[1].lower()
            elif match:
                target, size = match[1], match[2].lower()
            else:
                continue
            if not re.fullmatch(r"(?:item|line)\s*\d+", target, re.I) and any(word.lower() in COUNT_WORDS or word.isdigit() or word.lower() in {"add", "remove", "without", "no"} for word in tokenize(target)):
                continue
            target = re.sub(r"^(?:the|my)\s+", "", target, flags=re.I)
            try:
                number = target_line(target)
            except ValueError:
                ranked = []
                spoken = " ".join(phrase_key(target))
                for i, line in enumerate(previous["lines"], 1):
                    item = menu.by_id.get(line["menu_item_id"])
                    if item:
                        score = max(SequenceMatcher(None, spoken, " ".join(alias)).ratio() for alias in Menu.aliases(item))
                        ranked.append((score, i))
                ranked.sort(reverse=True)
                if not ranked or ranked[0][0] < 0.82 or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.12:
                    raise ValueError("Name each drink clearly, or use its item number, such as 'make item 1 large'.")
                number = ranked[0][1]
            edits.append((number, size))
        if edits:
            if len(edits) != len(parts) or len({number for number, _ in edits}) != len(edits):
                raise ValueError("Give one clear size for each named item. Your order was kept.")
            chunks = clauses()
            for number, size in edits:
                old = previous["lines"][number - 1]
                item = menu.by_id.get(old["menu_item_id"], {})
                choices = Menu.resolve(size, item.get("sizes", []))
                if len(choices) != 1:
                    raise ValueError(f"{item.get('name', 'This item')} does not offer size {size}.")
                local = OrderSession(menu, {"menu_id": menu.id, "utterance": chunks[number - 1]})
                updated = local.process(f"make it {size}", tagger)
                if len(updated["lines"]) != 1 or updated["lines"][0]["size"] != choices[0]["id"]:
                    raise ValueError("Could not apply that size change. Your order was kept.")
                chunks[number - 1] = updated["order_text"]
            session.utterance = " and ".join(chunks)
            result = parse(session.utterance)
            before = [(line["menu_item_id"], line["quantity"]) for line in previous["lines"]]
            after = [(line["menu_item_id"], line["quantity"]) for line in result["lines"]]
            if before != after:
                raise ValueError("Could not apply those changes without changing other items. Your order was kept.")
            return {**result, "state": session.state(), "turn_intent": "clarification_reply"}

    removal = re.fullmatch(r"(?:(?:can|could|would) you (?:please )?|please )?(?:remove|delete|cancel|drop|take off)\s+(.+?)(?:\s+from (?:my|the) order)?[.!?]*", text.strip(), re.I)
    if removal and removal[1].lower() not in {"order", "the order", "everything"}:
        number = target_line(removal[1])
        chunks = clauses()
        del chunks[number - 1]
        session.utterance = " and ".join(chunks)
        result = parse(session.utterance) if chunks else session.process("cancel order", tagger)
        return {**result, "state": session.state(), "turn_intent": "removal"}

    swap = re.fullmatch(r"(.+?)\s+instead of\s+(.+?)[.!?]*", text.strip(), re.I)
    if swap:
        replacement, target = swap.groups()
        target = re.sub(r"^(?:the|my)\s+", "", target, flags=re.I)
        prefix = r"^(?:(?:can|could|may) i (?:please )?(?:have|get|do)|(?:then )?(?:do|get|have)|please|i(?:'d| would)? like)\s+"
        while (cleaned := re.sub(prefix, "", replacement, flags=re.I)) != replacement:
            replacement = cleaned
        if previous and not previous["lines"] and phrase_key(target) and set(phrase_key(target)) <= set(phrase_key(previous["order_text"])):
            session.utterance = ""
            previous = None
        else:
            edit_line = target_line(target)
            old = previous["lines"][edit_line - 1]
            new = parse(replacement)
            if len(new["lines"]) != 1 or new["lines"][0]["menu_item_id"] not in menu.by_id:
                raise ValueError("Not on this menu. Choose a listed replacement; your order was kept.")
            words = tokenize(replacement)
            anchor = new["item_spans"][0][0]
            if not any(word.lower() in COUNT_WORDS or word.isdigit() for word in words[:anchor]) and isinstance(old["quantity"], int):
                replacement = str(old["quantity"]) + " " + replacement
            new_item = menu.by_id[new["lines"][0]["menu_item_id"]]
            if new["lines"][0]["size"] == "not mentioned" and old["size"] in {size["id"] for size in new_item["sizes"]}:
                replacement = old["size"] + " " + replacement
        text = replacement
    incoming = parse(text)
    additive = re.match(r"(?:and|add|also|another|plus)\b", text.strip(), re.I)
    correction = re.match(r"(?:actually|sorry|change|make|no|without|cancel|remove|start over)\b", text.strip(), re.I)
    if previous and edit_line is None and previous["needs_clarification"] and incoming["lines"] and incoming["status"] != "needs_context" and not additive and not correction:
        pending = {q["line"] for q in previous["clarifications"] if q.get("line")}
        if len(pending) == 1:
            edit_line = pending.pop()
        elif pending:
            raise ValueError("Select Fix item beside the item you want to replace, or start with 'add' to add an item.")
    if edit_line is not None:
        if not previous or not 1 <= edit_line <= len(previous["lines"]):
            raise ValueError("Choose an existing item to fix.")
        if not incoming["lines"] or incoming["status"] == "needs_context":
            chunks = clauses()
            local = OrderSession(menu, {"menu_id": menu.id, "utterance": chunks[edit_line - 1]})
            resolved = local.process(text, tagger)
            if resolved.get("reply_unresolved") or not resolved.get("lines"):
                raise ValueError("Please answer the missing choice or repeat the complete corrected item.")
            chunks[edit_line - 1] = resolved["order_text"]
            session.utterance = " and ".join(chunks)
            result = parse(session.utterance)
            return {**result, "state": session.state(), "turn_intent": "clarification_reply"}
        if len(incoming["lines"]) != 1:
            raise ValueError("Repeat one complete corrected item, including its quantity and choices.")
        chunks = clauses()
        chunks[edit_line - 1] = text
        session.utterance = " and ".join(chunks)
        result = parse(session.utterance)
        session.utterance = result["order_text"]
        result["turn_intent"] = "replacement"
    else:
        result = session.process(text, tagger)
    return {**result, "state": session.state()}


def make_handler(menus, default_menu_id, model_paths, transcriber):
    page = Path(__file__).with_suffix(".html").read_bytes()
    inference_lock = Lock()
    taggers = {}
    for backend, path in model_paths.items():
        if model_ready(backend, path):
            taggers[backend] = load_tagger(backend, path)
            if backend == "bert":
                import torch
                taggers[backend].device = torch.device("cpu")
                taggers[backend].model.to("cpu")

    class DemoHandler(BaseHTTPRequestHandler):
        def send_body(self, status, content_type, payload):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, result):
            self.send_body(
                status, "application/json; charset=utf-8",
                json.dumps(result, ensure_ascii=False).encode("utf-8"),
            )

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/":
                self.send_body(200, "text/html; charset=utf-8", page)
            elif route == "/api/options":
                self.send_json(200, {
                    "default_menu": default_menu_id,
                    "menus": [{"id": key, "label": menu_label(key), "items": [
                        {"name": item["name"], "available": item.get("available", True),
                         "sizes": [x["name"] for x in item["sizes"]],
                         "options": [{"name": group["name"], "required": group.get("required", False),
                                      "choices": [x["name"] for x in group["choices"]]} for group in item["option_groups"]]}
                        for item in menu.items]} for key, menu in menus.items()],
                    "backends": [
                        {"id": key, "label": key.upper(), "available": model_ready(key, path)}
                        for key, path in model_paths.items()
                    ],
                })
            else:
                self.send_error(404)

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path not in {"/api/order", "/api/order-text"}:
                self.send_json(404, {"error": "Unknown endpoint."})
                return

            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.send_json(411, {"error": "The recording length is missing."})
                return
            if size > MAX_AUDIO_BYTES:
                self.send_json(413, {"error": "The recording is too large. Try a shorter order."})
                return
            if size <= 0:
                self.send_json(400, {"error": "The recording is empty."})
                return
            text_mode = url.path == "/api/order-text"
            if not text_mode and self.headers.get_content_maintype() not in {"audio", "video"}:
                self.send_json(415, {"error": "Send an audio recording."})
                return

            recording = self.rfile.read(size)
            if len(recording) != size:
                self.send_json(400, {"error": "The recording was incomplete."})
                return

            choices = parse_qs(url.query, keep_blank_values=True)
            try:
                if text_mode:
                    payload = json.loads(recording)
                    if not isinstance(payload, dict):
                        raise ValueError("Invalid request")
                    text = payload.get("text")
                    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                        raise ValueError("Enter a reply of at most 2,000 characters.")
                    choices = {key: [payload[key]] for key in ("menu", "backend") if key in payload}
                    state = payload.get("state", {})
                    edit_line = payload.get("edit_line")
                else:
                    raw_state = choices.get("state", ["{}"])[0]
                    if len(raw_state) > 16000:
                        raise ValueError("Start a new order; this conversation is too long.")
                    state = json.loads(raw_state)
                    edit_line = choices.get("edit_line", [None])[0]
                if edit_line is not None:
                    edit_line = int(edit_line)
                if not isinstance(state, dict) or len(json.dumps(state)) > 16000:
                    raise ValueError("Invalid order state. Start a new order.")
            except (ValueError, TypeError, UnicodeDecodeError) as error:
                self.send_json(400, {"error": str(error)})
                return
            menu_id = choices.get("menu", [default_menu_id])[0]
            backend = choices.get("backend", [next(iter(taggers), "crf")])[0]
            if not isinstance(menu_id, str) or not isinstance(backend, str) or menu_id not in menus or backend not in model_paths:
                self.send_json(400, {"error": "Select a valid menu and model."})
                return
            if not model_ready(backend, model_paths[backend]):
                self.send_json(503, {"error": f"The local {backend.upper()} model is unavailable."})
                return
            menu = menus[menu_id]

            try:
                with inference_lock:
                    tagger = taggers[backend]
                    if text_mode:
                        transcription = {"text": text, "source": "typed"}
                    else:
                        with NamedTemporaryFile(suffix=".audio") as audio_file:
                            audio_file.write(recording)
                            audio_file.flush()
                            transcription = transcriber.transcribe(audio_file.name, menu=menu)
                    if not transcription["text"].strip():
                        self.send_json(422, {"error": "Whisper found no speech. Your order was kept; try again."})
                        return
                    result = process_demo_turn(menu, state, transcription["text"], tagger, edit_line)
                    result["transcription"] = transcription
            except FFmpegError:
                self.send_json(422, {"error": "The recording could not be decoded."})
                return
            except ValueError as error:
                self.send_json(422, {"error": str(error)})
                return
            except Exception:
                logging.exception("Local voice ordering failed")
                self.send_json(500, {"error": "The models could not process the recording. Check the terminal log."})
                return

            unavailable_codes = {"unknown_item", "no_items_recognized", "unavailable_item", "unsupported_customization", "unavailable_customization", "unavailable_option", "unsupported_size", "unavailable_size"}
            result["not_on_menu"] = [{"line": issue.get("line"), "text": issue.get("text") or issue.get("option_id") or issue.get("item_id") or "Requested item",
                                      "message": "Not on this menu", "code": issue["code"]} for issue in result["issues"] if issue["code"] in unavailable_codes]
            result["not_on_menu"].extend({"line": note.get("line"), "text": note["text"], "message": "Not on this menu", "code": note["code"]}
                                              for note in result.get("notes", []) if note["code"] == "unresolved_food_detail")
            for question in result.get("clarifications", []):
                number = question.get("line")
                item = menu.by_id.get(result["lines"][number - 1]["menu_item_id"], {}) if number else {}
                field = question["field"]
                options = next((g["choices"] for g in item.get("option_groups", []) if g["id"] == field), [])
                labels = {x["id"]: x["name"] for x in options}
                labels.update(question.get("choice_labels", {}))
                question["display_choices"] = [labels.get(key, key.replace("_", " ")) for key in question["choices"]]
            for line in result["lines"]:
                item = menu.by_id.get(line["menu_item_id"], {})
                line["show_size"] = bool(item.get("sizes"))
                line["not_on_menu"] = not item or not item.get("available", True)
                line["display_name"] = item.get("name") or line.get("requested_item") or "Unresolved item"
                line["display_options"] = []
                for group in item.get("option_groups", []):
                    selected = line.get("options", {}).get(group["id"])
                    if not selected or selected == "not mentioned":
                        continue
                    selected = selected if isinstance(selected, list) else [selected]
                    labels = {choice["id"]: choice["name"] for choice in group["choices"]}
                    line["display_options"].append(group["name"] + ": " + ", ".join(labels.get(value, value) for value in selected))
                names = {option["id"]: option["name"] for option in item.get("customizations", [])}
                for option in line["customizations"]:
                    option["display_name"] = names.get(option["option_id"]) or option.get("requested_option") or option["option_id"]
            result.update(backend=backend, menu_name=menu_label(menu_id))
            self.send_json(200, result)

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--menu", type=Path, default=Path("menus/mcdonalds.json"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/bert/model"),
                        help="BERT checkpoint directory")
    parser.add_argument("--crf-model", type=Path, default=Path("artifacts/crf_next/model.crfsuite"))
    parser.add_argument("--whisper-model", default="large-v3")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--compute-type", default="int8_float16", choices=["int8", "int8_float16", "float16", "float32"])
    parser.add_argument("--whisper-cache", type=Path, default=Path("artifacts/whisper"))
    parser.add_argument("--offline", action="store_true", help="Load cached Whisper weights only")
    args = parser.parse_args()

    if args.device == "auto":
        import ctranslate2
        args.device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    default_menu = Menu.load(args.menu)
    menus = {default_menu.id: default_menu}
    for path in sorted(Path("menus").glob("*.json")):
        try:
            menu = Menu.load(path)
        except (ValueError, OSError) as error:
            logging.warning("Skipping menu %s: %s", path, error)
            continue
        menus.setdefault(menu.id, menu)

    transcriber = WhisperTranscriber(
        model=args.whisper_model, device=args.device, compute_type="int8" if args.device == "cpu" else args.compute_type,
        menu_prompt=True, beam_size=5, vad_filter=False,
        cache_dir=args.whisper_cache, offline=args.offline,
    )
    handler = make_handler(menus, default_menu.id, {"crf": args.crf_model, "bert": args.model}, transcriber)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Voice Order is running at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
