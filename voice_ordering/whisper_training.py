"""Prepare audio and fine-tune Whisper on CUDA."""

import hashlib
import json
import random
import re
import math
from datetime import datetime, timezone
from pathlib import Path

from .data import read_jsonl, write_jsonl
from .speech import word_errors
from .text import stem


def configure_generation(model):
    """Configure transcription without legacy forced decoder tokens."""
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.return_timestamps = False
    model.generation_config.max_length = 128
    multilingual = getattr(model.generation_config, "is_multilingual", False)
    model.generation_config.language = "en" if multilingual else None
    model.generation_config.task = "transcribe" if multilingual else None


def food_spans(row, menus):
    """Locate menu words in a training transcript."""
    from .menu import Menu

    path = row["menu"]
    if path not in menus:
        stop = {"a", "an", "the", "and", "or", "with", "without", "of", "on", "in", "no", "not", "to", "for", "from", "yes"}
        vocabulary = set()
        for item in Menu.load(path).items:
            entries = [item, *item["sizes"], *item["customizations"], *item["styles"], *item["containers"], *item["volumes"]]
            for entry in entries:
                for name in [entry["name"], *entry.get("aliases", [])]:
                    vocabulary.update(stem(word) for word in re.findall(r"\w+(?:['’]\w+)*", name) if stem(word) not in stop)
        menus[path] = vocabulary
    return [(match.start(), match.end()) for match in re.finditer(r"\w+(?:['’]\w+)*", row["text"])
            if stem(match.group()) in menus[path]]


def collate_audio(features, start_token):
    """Stack audio features and mask padded decoder targets."""
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence

    batch = {key: torch.as_tensor(np.stack([row[key] for row in features]))
             for key in ("input_features", "attention_mask")}
    labels, weights = [], []
    for row in features:
        start = int(row["labels"][0] == start_token)
        labels.append(torch.tensor(row["labels"][start:], dtype=torch.long))
        if "label_weights" in row:
            weights.append(torch.tensor(row["label_weights"][start:], dtype=torch.float32))
    batch["labels"] = pad_sequence(labels, batch_first=True, padding_value=-100)
    if weights:
        if len(weights) != len(features):
            raise ValueError("Cannot mix weighted and unweighted training targets")
        batch["label_weights"] = pad_sequence(weights, batch_first=True, padding_value=0)
    return batch


def weighted_token_loss(logits, labels, weights):
    """Weight menu target tokens while excluding masked labels."""
    import torch.nn.functional as functional

    losses = functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                      ignore_index=-100, reduction="none").reshape_as(labels)
    weights = weights * labels.ne(-100)
    return (losses * weights).sum() / weights.sum().clamp_min(1)


def prepare_audio(manifests, output, seed=42, keep_validation=None):
    """Keep related tasks and duplicate recordings in the same split."""
    rows, parents, seen = [], {}, {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            key = parents[key]
        return key

    for manifest in map(Path, manifests):
        for row in read_jsonl(manifest):
            audio = (manifest.parent / row["audio"]).resolve()
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            if digest != row.get("audio_sha256", digest):
                raise ValueError(f"Audio checksum mismatch: {audio}")
            if not row["text"].strip():
                raise ValueError("Audio references must be nonempty")
            task = "task:" + row["task_id"]
            parents[root("audio:" + digest)] = root(task)
            if row["id"] in seen and seen[row["id"]] != (digest, row["text"], row["task_id"]):
                raise ValueError(f"Conflicting clip ID: {row['id']}")
            if row["id"] not in seen:
                rows.append({**row, "audio": str(audio), "audio_sha256": digest,
                             "menu": str((manifest.parent / row["menu"]).resolve())})
                seen[row["id"]] = (digest, row["text"], row["task_id"])
    groups = sorted({root("task:" + row["task_id"]) for row in rows})
    if len(groups) < 2:
        raise ValueError("Need at least two independent task groups")
    retained = load_audio_split(keep_validation) if keep_validation else []
    retained_ids = {row["id"] for row in retained}
    if retained:
        for row in retained:
            if seen.get(row["id"]) != (row["audio_sha256"], row["text"], row["task_id"]):
                raise ValueError(f"Preserved validation clip missing or changed: {row['id']}")
        validation = {root("task:" + row["task_id"]) for row in retained}
    else:
        random.Random(seed).shuffle(groups)
        validation = set(groups[:max(1, round(len(groups) * 0.2))])
    splits = {"train": [], "validation": []}
    seen_audio, excluded = set(), 0
    ordered = sorted(rows, key=lambda row: row["id"] not in retained_ids) if retained else rows
    for row in ordered:
        if row["audio_sha256"] in seen_audio:
            continue
        seen_audio.add(row["audio_sha256"])
        group = root("task:" + row["task_id"])
        if retained and group in validation and row["id"] not in retained_ids:
            excluded += 1
            continue
        splits["validation" if group in validation else "train"].append({**row, "group_id": group})
    if retained:
        by_id = {row["id"]: row for row in splits["validation"]}
        if set(by_id) != retained_ids:
            raise ValueError("Preserved validation contains duplicate audio under different IDs")
        splits["validation"] = [by_id[row["id"]] for row in retained]
    if not all(splits.values()):
        raise ValueError("Training and validation must both be nonempty")
    validate_splits(splits["train"], splits["validation"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        write_jsonl(output / f"{name}.jsonl", records)
    report = {"seed": seed, "examples": {name: len(records) for name, records in splits.items()},
              "split": "Preserved validation clips; related tasks excluded from training" if retained else "80/20 by task group; identical audio hashes are joined and deduplicated",
              "kept_validation": str(keep_validation) if keep_validation else None,
              "excluded_related_clips": excluded,
              "scope": "Development split, not a speaker-independent or untouched final test",
              "manifests": {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in manifests}}
    (output / "split.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_audio_split(path):
    """Resolve recordings and verify their checksums."""
    path = Path(path)
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"Empty audio split: {path}")
    for row in rows:
        row["audio"] = str((path.parent / row["audio"]).resolve())
        if row.get("menu"):
            row["menu"] = str((path.parent / row["menu"]).resolve())
        digest = hashlib.sha256(Path(row["audio"]).read_bytes()).hexdigest()
        if not row["text"].strip() or digest != row["audio_sha256"]:
            raise ValueError(f"Invalid audio reference: {row['id']}")
    return rows


def augment_audio(audio, rng):
    """Apply mild gain and background noise to training audio."""
    import numpy as np

    augmented = audio * rng.uniform(0.8, 1.2)
    if rng.random() < 0.5:
        rms = float(np.sqrt(np.mean(augmented ** 2)))
        noise = rng.normal(0, rms / (10 ** (rng.uniform(20, 30) / 20)), len(audio))
        augmented = augmented + noise
    return np.clip(augmented, -1, 1).astype(np.float32)


def validate_splits(training, validation):
    """Reject overlapping audio, tasks and groups."""
    for key in ("id", "audio_sha256", "task_id", "group_id"):
        first = {row[key] for row in training if key in row}
        second = {row[key] for row in validation if key in row}
        if first & second:
            raise ValueError(f"Training/validation overlap: {key}")


def attach_adapter(model, adapter=None, encoder_layers=0):
    """Load decoder adapters and optionally extend them to encoder layers."""
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    if not 0 <= encoder_layers <= model.config.encoder_layers:
        raise ValueError("Encoder adapter layers must be between zero and the encoder depth")
    config = PeftConfig.from_pretrained(adapter) if adapter else LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        target_modules=r"model\.decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q_proj|v_proj)",
    )
    if adapter and config.base_model_name_or_path != str(model.config._name_or_path):
        raise ValueError("Adapter and --pretrained must use the same base checkpoint")
    if adapter and not encoder_layers:
        return PeftModel.from_pretrained(model, adapter, is_trainable=True)
    if encoder_layers:
        if not isinstance(config.target_modules, str):
            raise ValueError("Encoder extension requires a regex-based project adapter")
        indices = "|".join(str(i) for i in range(model.config.encoder_layers - encoder_layers, model.config.encoder_layers))
        config.target_modules = rf"(?:{config.target_modules})|(?:model\.encoder\.layers\.(?:{indices})\.self_attn\.(q_proj|v_proj))"
    config.inference_mode = False
    model = get_peft_model(model, config)
    if adapter:
        loaded = set_peft_model_state_dict(model, load_peft_weights(str(adapter), device="cpu"))
        if loaded.unexpected_keys or any("lora_" in name and ".encoder." not in name for name in loaded.missing_keys):
            raise ValueError("Could not restore the existing decoder adapter completely")
    return model


def checkpoint_predictions(trainer, dataset, processor, rows, prefix, output):
    """Save validation transcripts and corpus metrics for one checkpoint."""
    import numpy as np

    prediction = trainer.predict(dataset, metric_key_prefix=prefix)
    hypotheses = processor.tokenizer.batch_decode(prediction.predictions, skip_special_tokens=True)
    labels = np.where(prediction.label_ids == -100, processor.tokenizer.pad_token_id, prediction.label_ids)
    references = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
    records = []
    for row, hypothesis, reference in zip(rows, hypotheses, references, strict=True):
        if word_errors(row["text"], reference)[0]:
            raise ValueError("Validation transcript changed during tokenization")
        errors, words = word_errors(row["text"], hypothesis)
        if not words:
            raise ValueError("Audio references must contain words")
        records.append({"id": row["id"], "reference_text": row["text"], "predicted_text": hypothesis,
                        "word_errors": errors, "reference_words": words, "word_error_rate": errors / words})
    prediction.metrics[f"{prefix}_wer"] = sum(row["word_errors"] for row in records) / sum(row["reference_words"] for row in records)
    write_jsonl(output, records)
    return prediction.metrics


def train(train_path, dev_path, output, pretrained="openai/whisper-base.en", epochs=3,
          learning_rate=1e-4, max_steps=None, seed=42, adapter=None, augment=False,
          extra_human_audio=None, encoder_layers=0, food_weight=1.0):
    """Train Whisper adapters and export a faster-whisper checkpoint."""
    import numpy as np
    import torch
    from faster_whisper.audio import decode_audio
    from peft import PeftModel
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              EarlyStoppingCallback, WhisperForConditionalGeneration, WhisperProcessor, set_seed)

    if not torch.cuda.is_available():
        raise RuntimeError("Whisper fine-tuning requires CUDA. Install CUDA PyTorch and check nvidia-smi.")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    if not math.isfinite(food_weight) or food_weight < 1:
        raise ValueError("Food token weight must be finite and at least one")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; choose a new --output for each run")
    training, validation = load_audio_split(train_path), load_audio_split(dev_path)
    validate_splits(training, validation)
    original_train_examples, expansion = len(training), None
    if extra_human_audio:
        from .audio_data import expand_training_audio
        training, expansion = expand_training_audio(training, validation, extra_human_audio, output / "data/extra")
        validate_splits(training, validation)
        train_path = output / "data/train.jsonl"
        write_jsonl(train_path, training)
    set_seed(seed)
    processor = WhisperProcessor.from_pretrained(pretrained)
    model = WhisperForConditionalGeneration.from_pretrained(pretrained)
    model.config.use_cache = False
    configure_generation(model)
    start_token = model.config.decoder_start_token_id
    model = attach_adapter(model, adapter, encoder_layers)
    model.print_trainable_parameters()

    class AudioDataset:
        def __init__(self, rows, augment=False, food_weight=1.0):
            self.rows = rows
            self.augment = augment
            if food_weight > 1 and not processor.tokenizer.is_fast:
                raise ValueError("Food weighting requires a fast Whisper tokenizer")
            encoded = processor.tokenizer([row["text"] for row in rows], return_offsets_mapping=food_weight > 1)
            self.labels = encoded.input_ids
            self.weights = None
            if food_weight > 1:
                menus, self.weights = {}, []
                for row, offsets in zip(rows, encoded.offset_mapping, strict=True):
                    spans = food_spans(row, menus)
                    self.weights.append([food_weight if end > start and any(a < end and b > start for a, b in spans) else 1.0
                                         for start, end in offsets])
            if any(len(labels) > 128 for labels in self.labels):
                raise ValueError("A transcript exceeds the 128-token training budget")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            audio = decode_audio(self.rows[index]["audio"], sampling_rate=16000)
            if not 0 < len(audio) <= 30 * 16000:
                raise ValueError("Training clips must be nonempty and at most 30 seconds")
            if self.augment:
                audio = augment_audio(audio, np.random)
            features = processor.feature_extractor(audio, sampling_rate=16000, return_attention_mask=True)
            result = {"input_features": features.input_features[0],
                      "attention_mask": features.attention_mask[0], "labels": self.labels[index]}
            if self.weights is not None:
                result["label_weights"] = self.weights[index]
            return result

    class FoodTrainer(Seq2SeqTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            weights = inputs.pop("label_weights", None)
            if weights is None:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            outputs = model(**inputs)
            loss = weighted_token_loss(outputs.logits, inputs["labels"], weights)
            return (loss, outputs) if return_outputs else loss

    def score(prediction):
        labels = np.where(prediction.label_ids == -100, processor.tokenizer.pad_token_id, prediction.label_ids)
        references = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
        hypotheses = processor.tokenizer.batch_decode(prediction.predictions, skip_special_tokens=True)
        counts = [word_errors(ref, hyp) for ref, hyp in zip(references, hypotheses, strict=True)]
        return {"wer": sum(errors for errors, _ in counts) / sum(words for _, words in counts)}

    args = Seq2SeqTrainingArguments(
        output_dir=str(output / "checkpoints"), num_train_epochs=epochs, max_steps=max_steps or -1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=learning_rate, warmup_ratio=0.1, fp16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        predict_with_generate=True, generation_max_length=128, generation_num_beams=5,
        remove_unused_columns=False, label_names=["labels"], logging_steps=5,
        report_to=[], push_to_hub=False, dataloader_num_workers=0, seed=seed,
    )
    validation_dataset = AudioDataset(validation)
    training_dataset = AudioDataset(training, augment, food_weight)
    trainer = FoodTrainer(model=model, args=args, train_dataset=training_dataset,
                          eval_dataset=validation_dataset, data_collator=lambda rows: collate_audio(rows, start_token),
                          processing_class=processor, compute_metrics=score)
    trainer.model_accepts_loss_kwargs = False
    print(f"Fine-tuning on {torch.cuda.get_device_name(0)}", flush=True)
    baseline = checkpoint_predictions(trainer, validation_dataset, processor, validation, "baseline", output / "baseline_predictions.jsonl")
    model.save_pretrained(output / "initial_adapter")
    trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=2))
    trainer.train()
    trainer.remove_callback(EarlyStoppingCallback)
    tuned = checkpoint_predictions(trainer, validation_dataset, processor, validation, "tuned", output / "tuned_predictions.jsonl")
    improved = tuned["tuned_wer"] < baseline["baseline_wer"]
    report = {"pretrained": pretrained, "device": "cuda", "gpu": torch.cuda.get_device_name(0),
              "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
              "train_examples": len(training), "validation_examples": len(validation),
              "original_train_examples": original_train_examples, "additional_human_audio": expansion,
              "encoder_layers_requested": encoder_layers,
              "trainable_parameters": {part: sum(p.numel() for name, p in model.named_parameters() if p.requires_grad and f".{part}." in name)
                                       for part in ("encoder", "decoder")},
              "epochs_requested": epochs, "steps": trainer.state.global_step, "seed": seed,
              "best_checkpoint": trainer.state.best_model_checkpoint,
              "learning_rate": learning_rate, "lora_rank": model.peft_config["default"].r,
              "food_token_weight": food_weight,
              "weighted_training_tokens": sum(weight > 1 for weights in training_dataset.weights or [] for weight in weights),
              "validation_loss_weighted": False,
              "starting_adapter": str(adapter) if adapter else None,
              "audio_augmentation": {"gain": [0.8, 1.2], "noise_probability": 0.5, "noise_snr_db": [20, 30]} if augment else None,
              "batch_size": 1, "gradient_accumulation": 8,
              "baseline": baseline, "fine_tuned": tuned,
              "improved_validation_wer": improved,
              "exported_selection": "fine_tuned" if improved else "initial_adapter",
              "exported_wer": tuned["tuned_wer"] if improved else baseline["baseline_wer"],
              "exported_predictions": "tuned_predictions.jsonl" if improved else "baseline_predictions.jsonl",
              "scope": "Development WER without menu hints; not held-out test or complete-order accuracy",
              "input_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                               for name, path in (("train", train_path), ("validation", dev_path))},
              "input_manifests": {"train": str(train_path), "validation": str(dev_path)}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not improved:
        model.cpu()
        base = WhisperForConditionalGeneration.from_pretrained(pretrained)
        base.generation_config = model.generation_config
        configure_generation(base)
        model = PeftModel.from_pretrained(base, output / "initial_adapter")
    model.save_pretrained(output / "adapter")
    processor.save_pretrained(output / "adapter")
    merged = model.cpu().merge_and_unload()
    torch.cuda.empty_cache()
    merged.config.use_cache = True
    configure_generation(merged)
    merged.save_pretrained(output / "model")
    processor.save_pretrained(output / "model")
    from ctranslate2.converters import TransformersConverter
    TransformersConverter(str(output / "model"), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(output / "ctranslate2"), quantization="float16")
    return report
