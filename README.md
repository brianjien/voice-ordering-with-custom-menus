# Voice Ordering

## Setup

```bash
python -m pip install -r requirements.txt
```

## Download datasets

Prepare the shared text training and validation data:

```bash
python -m voice_ordering download
python -m voice_ordering prepare
python -m voice_ordering verify-data
```

Download [DoorDash Audio Benchmarks](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks) and create the audio splits once:

```bash
python -c 'from voice_ordering.audio_data import download_audio; [download_audio(shard=i) for i in range(6)]'
python -m voice_ordering prepare-audio-splits
```

Keep the existing `data/processed/restaurant_audio/` folder after preparation. It contains 292 training, 70 validation, and 69 reserved-test clips. Follow the dataset [license](https://huggingface.co/datasets/doordash/doordash-audio-benchmarks/blob/main/LICENSE). The reserved test has already been evaluated; its recorded results are in `reports/final_test_summary.json`.

## Train

CRF uses CPU; BERT uses CUDA. Both commands use training-only augmentation.

```bash
python -m voice_ordering train --augment --output artifacts/crf_next
python -m voice_ordering train-bert --augment --epochs 3 --batch-size 8 --fp16 --output artifacts/bert
```

## Test and validate

```bash
python -m unittest discover -s tests -q
python -m voice_ordering evaluate --backend crf --model artifacts/crf_next/model.crfsuite --output artifacts/crf_next/text_validation.json
python -m voice_ordering evaluate --backend bert --model artifacts/bert/model --output artifacts/bert/text_validation.json
```

Run Whisper + CRF on audio validation, then reuse the same transcripts with BERT:

```bash
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend crf --model artifacts/crf_next/model.crfsuite --whisper-model large-v3 --device cuda --compute-type int8_float16 --no-vad --menu-prompt --beam-size 5 --output artifacts/current_validation/crf.json
python -m voice_ordering evaluate-audio --manifest data/processed/restaurant_audio/validation.jsonl --backend bert --model artifacts/bert/model --transcripts artifacts/current_validation/crf.json --output artifacts/current_validation/bert.json
```

For fish with pip-installed CUDA libraries, set the library path before GPU inference:

```fish
set -l cuda_libs (python -c 'import sysconfig; from pathlib import Path; print(":".join(str(p) for p in Path(sysconfig.get_path("purelib")).glob("nvidia/*/lib")))')
set -gx LD_LIBRARY_PATH $cuda_libs $LD_LIBRARY_PATH
```

## Demo

```bash
python -m voice_ordering.web_demo --device cuda --compute-type int8_float16 --offline
```

Open **http://localhost:8765/**. This command uses the Whisper weights cached by the audio evaluation. Use `--device cpu` for CPU speech inference. BERT runs on CPU in the demo to reserve GPU memory for Whisper.

Browse or search the read-only menu tabs, then record an order. **Record answer** and typed replies answer the pending clarification. Use **Fix item**, **Remove item**, or say “Coke instead of Pepsi” and “remove item 2.” Confirm with **Confirm order** or “that's my order.” **New order** clears the cart.

## Documents

- [Report](docs/CS441_Final_Report.docx)
- [Presentation](docs/CS441_Final_Presentation.pptx)
- [Model progress](reports/model_progress.md)
- [Reserved-test results](reports/final_test_summary.json)
