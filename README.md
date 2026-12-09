# Voice Ordering — Whisper, CRF and BERT

## Setup

Use Python 3.10 or newer. Run from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m voice_ordering download
python -m voice_ordering prepare
python -m voice_ordering verify-data
```

## Train

Train CRF or fine-tune BERT:

```bash
python -m voice_ordering train
python -m voice_ordering train-bert
```

CRF saves to `artifacts/crf/`; keep `model.crfsuite` and `model.features.json` together.
BERT saves its checkpoint and tokenizer to `artifacts/bert/model/`.
BERT training downloads its pretrained checkpoint on the first run. Use `--fp16` with a configured CUDA GPU or `--cpu` to force CPU training.
Whisper uses pretrained `base.en` weights and needs no project-specific training.

## Test

Run automated checks without downloading model weights:

```bash
python -m unittest discover -s tests -v
```

Evaluate either model on the same combined validation dataset:

```bash
python -m voice_ordering evaluate
python -m voice_ordering evaluate \
  --predictions artifacts/bert/validation_predictions.jsonl \
  --output artifacts/bert/metrics.json
```

The second command uses the predictions saved by BERT training.
Validation combines held-out synthetic examples and human PIZZA development examples.
The model-stage target is at least 80% exact label-sequence accuracy: every token label in an example must be correct.

Try text orders:

```bash
python -m voice_ordering order --menu menus/demo.json --text "two large pizzas with extra cheese and no onions"
python -m voice_ordering order --menu menus/demo.json --text "can i have a 1 burger uh no make it 2 bugers and a large fry"
```

Transcribe a recording or parse it with either model:

```bash
python -m voice_ordering transcribe --audio recordings/order.wav
python -m voice_ordering order --audio recordings/order.wav --menu menus/demo.json
python -m voice_ordering order --audio recordings/order.wav --menu menus/demo.json --backend bert
```

Whisper downloads and caches its model in `artifacts/whisper/` on the first audio run.
It runs on CPU by default. Use `--offline` after downloading, `--whisper-model small.en` for a larger model, or `--device cuda` with a configured CUDA GPU.
Audio results include the transcript and structured order; silence requires clarification.
Use `--menu menus/mcdonalds.json` or another menu JSON file to test a different restaurant.
