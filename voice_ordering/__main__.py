import argparse
import hashlib
import json
from pathlib import Path

from .data import prepare, read_jsonl, write_jsonl
from .download import download_all


def positive_int(value):
    """Parse a positive integer."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    """Run CRF project commands."""
    parser = argparse.ArgumentParser(description="CRF food order model")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download pinned FoodOrdering and PIZZA data")
    download.add_argument("--output", default="data/raw")
    prep = commands.add_parser("prepare", help="Prepare CRF training and validation data")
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
    prediction = commands.add_parser("predict", help="Extract fields from a transcript")
    prediction.add_argument("--model", default="artifacts/crf/model.crfsuite")
    prediction.add_argument("--text", required=True)
    order = commands.add_parser("order", help="Group a transcript into validated menu orders")
    order.add_argument("--model", default="artifacts/crf/model.crfsuite")
    order.add_argument("--menu", required=True)
    order.add_argument("--text", required=True)
    order_eval = commands.add_parser("evaluate-orders", help="Score complete text orders")
    order_eval.add_argument("--model", default="artifacts/crf/model.crfsuite")
    order_eval.add_argument("--menu", required=True)
    order_eval.add_argument("--gold", default="data/order_dev.jsonl")
    order_eval.add_argument("--predictions")
    order_eval.add_argument("--output", default="artifacts/crf/order_metrics.json")
    batch = commands.add_parser("batch-predict", help="Write CRF word predictions for a dataset")
    batch.add_argument("--model", default="artifacts/crf/model.crfsuite")
    batch.add_argument("--input", default="data/processed/validation.jsonl")
    batch.add_argument("--output", required=True)
    evaluation = commands.add_parser("evaluate", help="Evaluate the CRF on the validation dataset")
    evaluation.add_argument("--model", default="artifacts/crf/model.crfsuite")
    evaluation.add_argument("--gold", default="data/processed/validation.jsonl")
    evaluation.add_argument("--predictions")
    evaluation.add_argument("--output", default="artifacts/crf/metrics.json")
    verify = commands.add_parser("verify-data", help="Check dataset files against the frozen manifest")
    verify.add_argument("--data", default="data/processed")
    verify.add_argument("--manifest", default="data/shared/dataset_manifest.json")
    args = parser.parse_args()

    if args.command == "download":
        download_all(args.output)
    elif args.command == "prepare":
        print(json.dumps(prepare(args.raw, args.output, args.pizza_limit, args.generated_per_domain), indent=2))
    elif args.command == "train":
        from .crf import train
        print("Training CRF on CPU...", flush=True)
        report = train(read_jsonl(args.train), read_jsonl(args.dev), args.output, args.max_iterations, args.c1, args.c2, args.rare_weight)
        print(json.dumps({key: value for key, value in report.items() if key != "per_field"}, indent=2))
        print(f"Full report: {args.output}/metrics.json")
    elif args.command == "predict":
        from .crf import load_model, predict
        print(json.dumps(predict(load_model(args.model), args.text), indent=2, ensure_ascii=False))
    elif args.command == "order":
        from .menu import Menu
        from .crf import load_model
        from .orders import structure_order
        from .text import tokenize
        menu = Menu.load(args.menu)
        tokens = tokenize(args.text)
        result = structure_order(tokens, load_model(args.model).tag(tokens), menu)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "evaluate-orders":
        from .menu import Menu
        from .order_evaluation import evaluate_orders
        predictions = read_jsonl(args.predictions) if args.predictions else None
        tagger = None
        if predictions is None:
            from .crf import load_model
            tagger = load_model(args.model)
        report = evaluate_orders(read_jsonl(args.gold), Menu.load(args.menu), tagger, predictions)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    elif args.command == "batch-predict":
        from .crf import load_model
        tagger = load_model(args.model)
        rows = read_jsonl(args.input)
        write_jsonl(args.output, [{"id": row["id"], "tokens": row["tokens"], "predicted": tagger.tag(row["tokens"])} for row in rows])
        print(f"Wrote {len(rows)} predictions to {args.output}")
    elif args.command == "evaluate":
        from .evaluation import evaluate_records
        rows = read_jsonl(args.gold)
        if args.predictions:
            predictions = read_jsonl(args.predictions)
        else:
            from .crf import load_model
            tagger = load_model(args.model)
            predictions = [{"id": row["id"], "tokens": row["tokens"], "predicted": tagger.tag(row["tokens"])} for row in rows]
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
