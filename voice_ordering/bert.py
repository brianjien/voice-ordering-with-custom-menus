"""Fine-tune BERT on the shared word-level BIO labels."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from .data import read_jsonl, write_jsonl
from .evaluation import evaluate, evaluate_records, validate_examples
from .schema import LABEL2ID, LABELS, SCHEMA_VERSION

IGNORE_LABEL = -100


def first_subwords(word_ids):
    """Return the position of the first subword for each original token."""
    return [
        index
        for index, word_id in enumerate(word_ids)
        if word_id is not None and (index == 0 or word_id != word_ids[index - 1])
    ]


def encode_words(tokenizer, tokens, max_length, tags=None):
    """Keep one training label per original token, even for split words."""
    encoding = tokenizer(tokens, is_split_into_words=True, truncation=False)
    if len(encoding["input_ids"]) > max_length:
        raise ValueError(f"Order exceeds BERT's {max_length}-subword input limit")
    positions = first_subwords(encoding.word_ids())
    if len(positions) != len(tokens):
        raise ValueError("BERT tokenizer did not preserve every order token")
    features = dict(encoding)
    if tags is not None:
        labels = [IGNORE_LABEL] * len(encoding["input_ids"])
        for position, tag in zip(positions, tags, strict=True):
            labels[position] = LABEL2ID[tag]
        features["labels"] = labels
    return features, positions


def word_sequences(prediction_ids, label_ids):
    """Read the original-word predictions and references from padded batches."""
    predictions, references = [], []
    for prediction, reference in zip(prediction_ids, label_ids, strict=True):
        pairs = [
            (LABELS[guess], LABELS[gold])
            for guess, gold in zip(prediction, reference, strict=True)
            if gold != IGNORE_LABEL
        ]
        predictions.append([guess for guess, _ in pairs])
        references.append([gold for _, gold in pairs])
    return predictions, references


def train(train_path, dev_path, output_dir, pretrained, epochs, batch_size,
          learning_rate, seed, fp16=False, cpu=False, augment=False):
    """Train BERT and save the model, predictions, and shared validation metrics."""
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    train_rows, dev_rows = read_jsonl(train_path), read_jsonl(dev_path)
    for rows in (train_rows, dev_rows):
        validate_examples(rows)
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Each dataset split needs at least one row and unique IDs")
    if {row["id"] for row in train_rows} & {row["id"] for row in dev_rows}:
        raise ValueError("Training and validation example IDs overlap")

    from .crf import augment_training
    import torch

    if fp16 and not torch.cuda.is_available():
        raise RuntimeError("BERT --fp16 training requires an accessible CUDA GPU")

    fit_rows = augment_training(train_rows, dev_rows, seed) if augment else train_rows
    output_dir = Path(output_dir)
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(pretrained, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        pretrained, num_labels=len(LABELS), label2id=LABEL2ID,
        id2label=dict(enumerate(LABELS)),
    )
    if model.config.model_type != "bert" or not tokenizer.is_fast:
        raise ValueError("Use a BERT checkpoint with a fast tokenizer")
    max_length = min(tokenizer.model_max_length, model.config.max_position_embeddings)

    def prepare_rows(rows):
        return [encode_words(tokenizer, row["tokens"], max_length, row["tags"])[0] for row in rows]

    def score(result):
        predictions, references = word_sequences(result.predictions, result.label_ids)
        report = evaluate(references, predictions)
        return {
            "entity_micro_f1": report["entity_micro"]["f1"],
            "exact_tag_sequence_accuracy": report["exact_tag_sequence_accuracy"],
        }

    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="entity_micro_f1",
        greater_is_better=True,
        report_to=[],
        seed=seed,
        fp16=fp16,
        use_cpu=cpu,
    )
    dev_features = prepare_rows(dev_rows)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=prepare_rows(fit_rows),
        eval_dataset=dev_features,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=score,
        preprocess_logits_for_metrics=lambda logits, _: logits.argmax(dim=-1),
    )
    trainer.train()
    result = trainer.predict(dev_features)
    predictions, references = word_sequences(result.predictions, result.label_ids)
    if references != [row["tags"] for row in dev_rows]:
        raise ValueError("Validation labels changed during BERT tokenization or batching")
    records = [
        {"id": row["id"], "tokens": row["tokens"], "predicted": tags}
        for row, tags in zip(dev_rows, predictions, strict=True)
    ]
    report = evaluate_records(dev_rows, records)
    trainer.save_model(str(output_dir / "model"))
    write_jsonl(output_dir / "validation_predictions.jsonl", records)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "pretrained": str(pretrained),
        "pretrained_revision": getattr(model.config, "_commit_hash", None),
        "schema_version": SCHEMA_VERSION,
        "train_examples": len(train_rows),
        "fit_examples": len(fit_rows),
        "augmented_examples": len(fit_rows) - len(train_rows),
        "augmentation_seed": seed if augment else None,
        "fit_rows_sha256": hashlib.sha256(json.dumps(fit_rows, sort_keys=True).encode()).hexdigest(),
        "validation_examples": len(dev_rows),
        "input_sha256": {
            "train": hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),
            "validation": hashlib.sha256(Path(dev_path).read_bytes()).hexdigest(),
        },
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(args.device),
        "fp16": fp16,
        "packages": {name: version(name) for name in ("torch", "transformers", "accelerate")},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return report


class BERTTagger:
    """Load a fine-tuned BERT checkpoint and label original order tokens."""

    def __init__(self, path):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        path = Path(path)
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"No trained BERT checkpoint in {path}. Run train-bert first.")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True)
        if self.model.config.model_type != "bert" or self.model.config.id2label != dict(enumerate(LABELS)):
            raise ValueError("BERT checkpoint does not match the shared order label schema")
        self.max_length = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.torch = torch

    def tag(self, tokens):
        """Return one BIO label per input token."""
        return self.tag_batch([tokens])[0]

    def tag_batch(self, token_rows, batch_size=16):
        """Label several transcripts in bounded batches."""
        predictions = [[] for _ in token_rows]
        present = [(index, tokens) for index, tokens in enumerate(token_rows) if tokens]
        with self.torch.inference_mode():
            for start in range(0, len(present), batch_size):
                batch = present[start:start + batch_size]
                features, positions = zip(
                    *(encode_words(self.tokenizer, tokens, self.max_length) for _, tokens in batch)
                )
                encoded = self.tokenizer.pad(list(features), return_tensors="pt").to(self.device)
                label_ids = self.model(**encoded).logits.argmax(dim=-1).tolist()
                for (index, _), labels, first in zip(batch, label_ids, positions, strict=True):
                    predictions[index] = [LABELS[labels[position]] for position in first]
        return predictions
