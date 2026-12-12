"""Run the local browser demo for Whisper, BERT, and CRF ordering."""

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from av.error import FFmpegError

from .__main__ import load_tagger
from .menu import Menu
from .speech import WhisperTranscriber, parse_audio

MAX_AUDIO_BYTES = 10 * 1024 * 1024


def menu_label(menu_id):
    if menu_id == "mcdonalds-us-sample":
        return "McDonald’s sample menu"
    return menu_id.removesuffix("-demo").removesuffix("-sample").replace("-", " ").replace("_", " ").title()


def model_ready(backend, path):
    if backend == "bert":
        return (path / "config.json").is_file()
    return (
        path.is_file()
        and path.with_suffix(".features.json").is_file()
        and find_spec("pycrfsuite") is not None
        and find_spec("sklearn_crfsuite") is not None
    )


def make_handler(menus, default_menu_id, model_paths, transcriber):
    page = Path(__file__).with_suffix(".html").read_bytes()
    inference_lock = Lock()
    taggers = {}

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
                    "menus": [{"id": key, "label": menu_label(key)} for key in menus],
                    "backends": [
                        {"id": key, "label": key.upper(), "available": model_ready(key, path)}
                        for key, path in model_paths.items()
                    ],
                })
            else:
                self.send_error(404)

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/api/order":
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
            if self.headers.get_content_maintype() not in {"audio", "video"}:
                self.send_json(415, {"error": "Send an audio recording."})
                return

            recording = self.rfile.read(size)
            if len(recording) != size:
                self.send_json(400, {"error": "The recording was incomplete."})
                return

            choices = parse_qs(url.query, keep_blank_values=True)
            menu_id = choices.get("menu", [default_menu_id])[0]
            backend = choices.get("backend", ["bert"])[0]
            if menu_id not in menus or backend not in model_paths:
                self.send_json(400, {"error": "Select a valid menu and model."})
                return
            if not model_ready(backend, model_paths[backend]):
                self.send_json(503, {"error": f"The local {backend.upper()} model is unavailable."})
                return
            menu = menus[menu_id]

            try:
                with NamedTemporaryFile(suffix=".audio") as audio_file:
                    audio_file.write(recording)
                    audio_file.flush()
                    with inference_lock:
                        if backend not in taggers:
                            taggers[backend] = load_tagger(backend, model_paths[backend])
                        result = parse_audio(audio_file.name, transcriber, taggers[backend], menu)
                if not result["transcription"]["text"].strip():
                    self.send_json(422, {"error": "Whisper found no speech. Try recording again."})
                    return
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

            for line in result["lines"]:
                item = menu.by_id.get(line["menu_item_id"], {})
                line["display_name"] = item.get("name") or line.get("requested_item") or "Unresolved item"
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
    parser.add_argument("--crf-model", type=Path, default=Path("artifacts/crf_v4/model.crfsuite"))
    parser.add_argument("--whisper-model", default="base.en")
    parser.add_argument("--whisper-cache", type=Path, default=Path("artifacts/whisper"))
    parser.add_argument("--offline", action="store_true", help="Load cached Whisper weights only")
    args = parser.parse_args()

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
        model=args.whisper_model, device="cpu", compute_type="int8",
        cache_dir=args.whisper_cache, offline=args.offline,
    )
    handler = make_handler(menus, default_menu.id, {"bert": args.model, "crf": args.crf_model}, transcriber)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Voice Order is running at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
