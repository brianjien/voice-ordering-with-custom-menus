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

## GPT-6.2 Sol comparison on the reserved audio test

The report contains a teammate-reported exploratory comparison on shared **base.en** transcripts (GPT: 52/69). Its raw responses and replay are not included locally. The commands below default to the frozen **large-v3** replay, so they define a separate run and do not reproduce that base.en figure.

The GPT-6.2 Sol baseline uses the same menus, 69 clips, and two transcript conditions as the
recorded CRF and BERT runs. Supply the original `data/processed/restaurant_audio/test.jsonl`,
its `cohort_menus/` directory, and `artifacts/final_test/crf.json`. The original BERT replay file is
also supported via `--replay artifacts/final_test/bert.json`. The evaluator checks the manifest,
replay, and menus against the recorded hashes.

### Existing CRF and BERT figures

![CRF and BERT audio results on validation and the reserved test](docs/figures/audio_validation_test.png)

![CRF and BERT BIO sequence accuracy and entity F1 on text validation](docs/figures/text_validation.png)

GPT-6.2 Sol is scored on the audio transcript task below. The existing text figure reports BIO
sequence accuracy for CRF and BERT.

### Run the comparison

Configure `OPENAI_API_KEY` in your shell. The command sends menu and transcript text to the
Responses API using `gpt-6.2-sol` with reasoning effort set to `low`.

```bash
python -m voice_ordering.evaluate_llm_reserved --run-api --output artifacts/llm_reserved_api
```

For a manual run, generate the prompts using:

```bash
python -m voice_ordering.evaluate_llm_reserved --prepare-only
```

Use GPT-6.2 Sol in a new conversation for each prompt. Save each JSON response next to its
numbered prompt using the same filename with a `.json` extension. Add `"model": "gpt-6.2-sol"`
at the top level of the JSON alongside `"orders"` to record the model you selected. Then score
the saved responses:

```bash
python -m voice_ordering.evaluate_llm_reserved
```

The output directory contains `comparison.md` with all three systems' handled-turn rates and
`comparison.json` with per-clip outcomes. A turn qualifies when the parser returns a ready
order or specific questions covering all missing required choices. Verified final-cart accuracy
requires verified cart labels.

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
