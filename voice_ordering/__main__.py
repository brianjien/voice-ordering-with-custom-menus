import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .data import prepare, read_jsonl, write_jsonl
from .download import download_all
from .speech import DEFAULT_WHISPER_MODEL


def positive_int(value):
    """Parse a positive integer."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def file_sha256(path):
    """Hash model weights without loading the file into memory."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_tagger(backend, path):
    """Load either word tagger for the shared order pipeline."""
    if backend == "bert":
        from .bert import BERTTagger
        return BERTTagger(path or "artifacts/bert/model")
    from .crf import load_model
    return load_model(path or "artifacts/crf/model.crfsuite")


def audio_options(parser):
    """Add Whisper inference options."""
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL, help="Whisper model name or local model directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--whisper-cache", default="artifacts/whisper")
    parser.add_argument("--offline", action="store_true", help="Use an already downloaded Whisper model")
    parser.add_argument("--no-menu-hints", action="store_true", help="Disable menu vocabulary hints for Whisper")
    parser.add_argument("--retry-low-confidence", action="store_true", help="Retry uncertain menu-hinted decoding without hints")
    parser.add_argument("--compact-menu-hints", action="store_true", help="Prioritize distinct food names before size and spice variants")
    parser.add_argument("--beam-size", type=positive_int, default=5, help="Whisper decoding search width")
    parser.add_argument("--menu-prompt", action="store_true", help="Use menu vocabulary in Whisper's initial prompt instead of hotwords")
    vad = parser.add_mutually_exclusive_group()
    vad.add_argument("--vad-filter", dest="vad_filter", action="store_true", help="Enable voice activity detection")
    vad.add_argument("--no-vad", dest="vad_filter", action="store_false", help="Keep quiet speech (default)")
    parser.set_defaults(vad_filter=False)
    parser.add_argument("--compute-type", choices=["float16", "float32", "int8", "int8_float16"], help="Inference precision; int8_float16 reduces CUDA memory")


def main():
    """Run the voice ordering project commands."""
    parser = argparse.ArgumentParser(description="Whisper, CRF, and BERT food ordering")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download pinned FoodOrdering and PIZZA data")
    download.add_argument("--output", default="data/raw")
    audio_download = commands.add_parser("download-audio", help="Download public human restaurant-ordering recordings")
    audio_download.add_argument("--output")
    audio_download.add_argument("--source", choices=["doordash", "intercom"], default="doordash")
    audio_download.add_argument("--limit", type=positive_int)
    audio_download.add_argument("--shard", type=int, choices=range(6), default=0)
    audio_tests = commands.add_parser("prepare-audio-tests", help="Select and audit recordings by food/restaurant domain")
    audio_tests.add_argument("--manifests", nargs="+", required=True)
    audio_tests.add_argument("--exclude", nargs="+", required=True, help="Training and validation manifests to exclude")
    audio_tests.add_argument("--menus", default="menus")
    audio_tests.add_argument("--output", default="data/processed/food_audio_test.jsonl")
    audio_splits = commands.add_parser("prepare-audio-splits", help="Select menu-matched DoorDash orders and freeze task-level train/validation/test splits")
    audio_splits.add_argument("--raw", default="data/raw/doordash")
    audio_splits.add_argument("--output", default="data/processed/restaurant_audio")
    audio_splits.add_argument("--seed", type=int, default=42)
    prep = commands.add_parser("prepare", help="Prepare shared training and validation data")
    prep.add_argument("--raw", default="data/raw")
    prep.add_argument("--output", default="data/processed")
    prep.add_argument("--pizza-limit", type=positive_int, default=10000)
    prep.add_argument("--generated-per-domain", type=positive_int, default=400)
    training = commands.add_parser("train", help="Train and evaluate the CPU CRF")
    training.add_argument("--train", default="data/processed/train.jsonl")
    training.add_argument("--dev", default="data/processed/validation.jsonl", help="Combined labeled validation dataset")
    training.add_argument("--output", default="artifacts/crf")
    training.add_argument("--max-iterations", type=positive_int, default=150)
    training.add_argument("--c1", type=float, default=0.1)
    training.add_argument("--c2", type=float, default=0.1)
    training.add_argument("--rare-weight", type=positive_int, default=4)
    training.add_argument("--augment", action="store_true", help="Add training-only fillers, style contrasts and feature v4")
    audio_prep = commands.add_parser("prepare-audio", help="Split audio by task for Whisper fine-tuning")
    audio_prep.add_argument("--manifests", nargs="+", required=True)
    audio_prep.add_argument("--output", default="data/processed/audio")
    audio_prep.add_argument("--seed", type=int, default=42)
    audio_prep.add_argument("--keep-validation", help="Keep an existing validation cohort when adding training audio")
    whisper_training = commands.add_parser("train-whisper", help="Fine-tune Whisper adapters on CUDA")
    whisper_training.add_argument("--train", default="data/processed/restaurant_audio/train.jsonl")
    whisper_training.add_argument("--dev", default="data/processed/restaurant_audio/validation.jsonl")
    whisper_training.add_argument("--output", default="artifacts/whisper_finetuned")
    whisper_training.add_argument("--pretrained", default="openai/whisper-base.en")
    whisper_training.add_argument("--epochs", type=positive_int, default=3)
    whisper_training.add_argument("--learning-rate", type=float, default=1e-4)
    whisper_training.add_argument("--max-steps", type=positive_int)
    whisper_training.add_argument("--seed", type=int, default=42)
    whisper_training.add_argument("--adapter", help="Continue training from a saved LoRA adapter")
    whisper_training.add_argument("--augment-audio", action="store_true", help="Add mild training-only gain and noise")
    whisper_training.add_argument("--extra-human-audio", help="Expand training from downloaded DoorDash shards 0–4")
    whisper_training.add_argument("--encoder-layers", type=int, default=0, help="Also adapt the last N encoder layers")
    whisper_training.add_argument("--food-weight", type=float, default=1.0, help="Training loss weight for words in each clip's menu")
    bert_training = commands.add_parser("train-bert", help="Fine-tune BERT on the shared BIO labels")
    bert_training.add_argument("--train", default="data/processed/train.jsonl")
    bert_training.add_argument("--dev", default="data/processed/validation.jsonl")
    bert_training.add_argument("--output", default="artifacts/bert")
    bert_training.add_argument("--pretrained", default="google-bert/bert-base-uncased")
    bert_training.add_argument("--epochs", type=positive_int, default=3)
    bert_training.add_argument("--batch-size", type=positive_int, default=16)
    bert_training.add_argument("--learning-rate", type=float, default=2e-5)
    bert_training.add_argument("--seed", type=int, default=42)
    bert_training.add_argument("--augment", action="store_true", help="Add training-only fillers and style contrasts")
    device = bert_training.add_mutually_exclusive_group()
    device.add_argument("--fp16", action="store_true", help="Use mixed precision on a supported GPU")
    device.add_argument("--cpu", action="store_true", help="Force CPU training")
    prediction = commands.add_parser("predict", help="Extract fields from a transcript")
    prediction.add_argument("--model", default="artifacts/crf/model.crfsuite")
    prediction.add_argument("--text", required=True)
    order = commands.add_parser("order", help="Group a transcript into validated menu orders")
    order.add_argument("--backend", choices=["crf", "bert"], default="crf")
    order.add_argument("--model", help="Path to model weights or a BERT checkpoint directory")
    order.add_argument("--menu", required=True)
    order.add_argument("--session", help="JSON state file for follow-up replies and order changes")
    source = order.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--audio", help="Path to an audio recording")
    audio_options(order)
    speech = commands.add_parser("transcribe", help="Transcribe an English recording with Whisper")
    speech.add_argument("--audio", required=True)
    speech.add_argument("--menu", help="Menu JSON for restaurant vocabulary hints")
    audio_options(speech)
    audio_eval = commands.add_parser("evaluate-audio", help="Evaluate Whisper and order parsing on recorded speech")
    audio_eval.add_argument("--manifest", default="data/raw/doordash/manifest.jsonl")
    audio_eval.add_argument("--backend", choices=["crf", "bert"], default="crf")
    audio_eval.add_argument("--model")
    audio_eval.add_argument("--menu", help="Override the dataset's projected restaurant menus")
    audio_eval.add_argument("--output")
    audio_eval.add_argument("--transcripts", help="Replay a saved audio report's Whisper transcripts without rerunning ASR")
    audio_eval.add_argument("--final-test", action="store_true", help="Explicitly unlock the frozen test split once validation is complete")
    audio_options(audio_eval)
    order_eval = commands.add_parser("evaluate-orders", help="Score complete text orders")
    order_eval.add_argument("--backend", choices=["crf", "bert"], default="crf")
    order_eval.add_argument("--model")
    order_eval.add_argument("--menu", required=True)
    order_eval.add_argument("--gold", default="data/order_dev.jsonl")
    order_eval.add_argument("--predictions")
    order_eval.add_argument("--output", default="artifacts/crf/order_metrics.json")
    batch = commands.add_parser("batch-predict", help="Write word predictions for a dataset")
    batch.add_argument("--backend", choices=["crf", "bert"], default="crf")
    batch.add_argument("--model", help="Path to model weights or a BERT checkpoint directory")
    batch.add_argument("--input", default="data/processed/validation.jsonl")
    batch.add_argument("--output", required=True)
    evaluation = commands.add_parser("evaluate", help="Evaluate CRF or BERT on the shared validation dataset")
    evaluation.add_argument("--backend", choices=["crf", "bert"], default="crf")
    evaluation.add_argument("--model")
    evaluation.add_argument("--gold", default="data/processed/validation.jsonl")
    evaluation.add_argument("--predictions")
    evaluation.add_argument("--output", default="artifacts/crf/metrics.json")
    verify = commands.add_parser("verify-data", help="Check dataset files against the frozen manifest")
    verify.add_argument("--data", default="data/processed")
    verify.add_argument("--manifest", default="data/shared/dataset_manifest.json")
    args = parser.parse_args()

    if args.command == "download":
        download_all(args.output)
    elif args.command == "download-audio":
        if args.source == "intercom":
            from .audio_sets import download_intercom
            report = download_intercom(args.output or "data/raw/aic_drive_thru")
        else:
            from .audio_data import download_audio
            report = download_audio(args.output, args.limit, args.shard)
        print(json.dumps(report, indent=2))
    elif args.command == "prepare-audio-tests":
        from .audio_sets import prepare_tests
        print(json.dumps(prepare_tests(args.manifests, args.output, args.menus, args.exclude), indent=2))
    elif args.command == "prepare-audio-splits":
        from .audio_sets import prepare_splits
        print(json.dumps(prepare_splits(args.raw, args.output, args.seed), indent=2))
    elif args.command == "evaluate-audio":
        from .menu import Menu
        from .speech import WhisperTranscriber, evaluate_audio
        manifest = Path(args.manifest)
        split_file = manifest.parent / "split.json"
        if manifest.name == "test.jsonl" and split_file.is_file():
            if not args.final_test:
                parser.error("Frozen test split: finish validation, then use --final-test once")
            expected = json.loads(split_file.read_text())["splits"]["test"]["sha256"]
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
                parser.error("Frozen test manifest changed since split creation")
        cached = json.loads(Path(args.transcripts).read_text()) if args.transcripts else None
        if cached and cached.get("manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
            parser.error("Saved transcripts belong to a different audio manifest")
        transcriber = None if cached else WhisperTranscriber(args.whisper_model, args.device, args.whisper_cache, args.offline, not args.no_menu_hints, args.compute_type, args.vad_filter, args.menu_prompt, args.beam_size, args.compact_menu_hints, args.retry_low_confidence)
        tagger = load_tagger(args.backend, args.model)
        report = evaluate_audio(read_jsonl(manifest), transcriber, tagger,
                                manifest.parent, Menu.load(args.menu) if args.menu else None, cached)
        report["manifest"] = str(manifest)
        report["backend"] = args.backend
        model_path = Path(args.model or ("artifacts/bert/model" if args.backend == "bert" else "artifacts/crf/model.crfsuite"))
        model_files = sorted(p for p in model_path.iterdir() if p.is_file()) if model_path.is_dir() else [model_path, model_path.with_suffix(".features.json")]
        report["model_sha256"] = {str(p): file_sha256(p) for p in model_files if p.is_file()}
        report["parser_device"] = str(getattr(tagger, "device", "cpu"))
        report["asr_rerun"] = cached is None
        report["whisper_model"] = cached["whisper_model"] if cached else args.whisper_model
        report["retry_low_confidence"] = cached.get("retry_low_confidence", False) if cached else args.retry_low_confidence
        report["compact_menu_hints"] = cached.get("compact_menu_hints", False) if cached else args.compact_menu_hints
        report["beam_size"] = cached.get("beam_size", 5) if cached else args.beam_size
        report["menu_hints"] = cached["menu_hints"] if cached else not args.no_menu_hints
        report["menu_prompt"] = cached.get("menu_prompt", False) if cached else args.menu_prompt and not args.no_menu_hints
        report["vad_filter"] = cached["vad_filter"] if cached else args.vad_filter
        report["compute_type"] = cached["compute_type"] if cached else transcriber.compute_type
        report["device"] = cached["device"] if cached else transcriber.device
        if cached:
            report["transcript_evidence"] = {"path": args.transcripts, "sha256": hashlib.sha256(Path(args.transcripts).read_bytes()).hexdigest()}
        report["menu_sha256"] = {str(manifest.parent / row["menu"]): hashlib.sha256((manifest.parent / row["menu"]).read_bytes()).hexdigest()
                                  for row in read_jsonl(manifest)} if not args.menu else {args.menu: hashlib.sha256(Path(args.menu).read_bytes()).hexdigest()}
        report["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        report["source_sha256"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                   for name in ("speech.py", "orders.py", "menu.py", "crf.py", "bert.py", "__main__.py", "audio_sets.py", "conversation.py")}
        output = Path(args.output or f"artifacts/audio/{args.backend}_metrics.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key not in {"results", "menu_sha256"}}, indent=2))
    elif args.command == "prepare":
        print(json.dumps(prepare(args.raw, args.output, args.pizza_limit, args.generated_per_domain), indent=2))
    elif args.command == "prepare-audio":
        from .whisper_training import prepare_audio
        print(json.dumps(prepare_audio(args.manifests, args.output, args.seed, args.keep_validation), indent=2))
    elif args.command == "train-whisper":
        from .whisper_training import train
        print(json.dumps(train(args.train, args.dev, args.output, args.pretrained, args.epochs,
                               args.learning_rate, args.max_steps, args.seed, args.adapter, args.augment_audio,
                               args.extra_human_audio, args.encoder_layers, args.food_weight), indent=2))
    elif args.command == "train":
        from .crf import train
        print("Training CRF on CPU...", flush=True)
        report = train(read_jsonl(args.train), read_jsonl(args.dev), args.output, args.max_iterations, args.c1, args.c2, args.rare_weight, args.augment)
        print(json.dumps({key: value for key, value in report.items() if key != "per_field"}, indent=2))
        print(f"Full report: {args.output}/metrics.json")
    elif args.command == "train-bert":
        from .bert import train
        report = train(
            args.train, args.dev, args.output, args.pretrained, args.epochs,
            args.batch_size, args.learning_rate, args.seed, fp16=args.fp16, cpu=args.cpu, augment=args.augment,
        )
        print(json.dumps({key: value for key, value in report.items() if key != "per_field"}, indent=2))
        print(f"Full report: {args.output}/metrics.json")
    elif args.command == "predict":
        from .crf import load_model, predict
        print(json.dumps(predict(load_model(args.model), args.text), indent=2, ensure_ascii=False))
    elif args.command in {"order", "transcribe"}:
        from .menu import Menu
        from .orders import structure_order
        from .text import tokenize
        from .speech import WhisperTranscriber, parse_audio
        try:
            if args.command == "transcribe":
                transcriber = WhisperTranscriber(args.whisper_model, args.device, args.whisper_cache, args.offline, not args.no_menu_hints, args.compute_type, args.vad_filter, args.menu_prompt, args.beam_size, args.compact_menu_hints, args.retry_low_confidence)
                result = transcriber.transcribe(args.audio, menu=Menu.load(args.menu) if args.menu else None)
            else:
                menu = Menu.load(args.menu)
                tagger = load_tagger(args.backend, args.model)
                if args.session:
                    from .conversation import OrderSession
                    state_path = Path(args.session)
                    state = json.loads(state_path.read_text()) if state_path.exists() else None
                    session = OrderSession(menu, state)
                    if args.audio:
                        transcriber = WhisperTranscriber(args.whisper_model, args.device, args.whisper_cache, args.offline, not args.no_menu_hints, args.compute_type, args.vad_filter, args.menu_prompt, args.beam_size, args.compact_menu_hints, args.retry_low_confidence)
                        transcription = transcriber.transcribe(args.audio, menu)
                        result = {**session.process(transcription["text"], tagger), "transcription": transcription}
                    else:
                        result = session.process(args.text, tagger)
                    state_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = state_path.with_suffix(state_path.suffix + ".tmp")
                    temporary.write_text(json.dumps(session.state(), indent=2) + "\n")
                    temporary.replace(state_path)
                elif args.audio:
                    transcriber = WhisperTranscriber(args.whisper_model, args.device, args.whisper_cache, args.offline, not args.no_menu_hints, args.compute_type, args.vad_filter, args.menu_prompt, args.beam_size, args.compact_menu_hints, args.retry_low_confidence)
                    result = parse_audio(args.audio, transcriber, tagger, menu)
                else:
                    tokens = tokenize(args.text)
                    result = structure_order(tokens, tagger.tag(tokens), menu, tagger)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            parser.exit(1, f"Error: {exc}\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "evaluate-orders":
        from .menu import Menu
        from .order_evaluation import evaluate_orders
        predictions = read_jsonl(args.predictions) if args.predictions else None
        tagger = None
        if predictions is None:
            tagger = load_tagger(args.backend, args.model)
        report = evaluate_orders(read_jsonl(args.gold), Menu.load(args.menu), tagger, predictions)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    elif args.command == "batch-predict":
        from .text import tokenize
        tagger = load_tagger(args.backend, args.model)
        rows = read_jsonl(args.input)
        tokens = [row["tokens"] if "tokens" in row else tokenize(row["text"]) for row in rows]
        predictions = tagger.tag_batch(tokens) if args.backend == "bert" else [tagger.tag(row) for row in tokens]
        write_jsonl(args.output, [
            {"id": row["id"], "tokens": words, "predicted": labels}
            for row, words, labels in zip(rows, tokens, predictions, strict=True)
        ])
        print(f"Wrote {len(rows)} predictions to {args.output}")
    elif args.command == "evaluate":
        from .evaluation import evaluate_records
        rows = read_jsonl(args.gold)
        if args.predictions:
            predictions = read_jsonl(args.predictions)
        else:
            tagger = load_tagger(args.backend, args.model)
            tokens = [row["tokens"] for row in rows]
            labels = tagger.tag_batch(tokens) if args.backend == "bert" else [tagger.tag(words) for words in tokens]
            predictions = [{"id": row["id"], "tokens": row["tokens"], "predicted": tags} for row, tags in zip(rows, labels, strict=True)]
        report = evaluate_records(rows, predictions)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not args.predictions:
            write_jsonl(output.with_name("validation_predictions.jsonl"), predictions)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "per_field"}, indent=2))
    elif args.command == "verify-data":
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        for filename, expected in manifest["files"].items():
            path = Path(args.data) / filename
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
                parser.error(f"Dataset mismatch: {path}. Use the pinned sources and preparation options.")
        print(f"All dataset files match schema {manifest['schema_version']} and the frozen manifest.")


if __name__ == "__main__":
    main()
