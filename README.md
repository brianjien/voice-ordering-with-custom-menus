# Voice Ordering — CRF

## Setup

Use Python 3.10 or newer. Run these commands from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m voice_ordering download
python -m voice_ordering prepare
python -m voice_ordering verify-data
```

## Train

```bash
python -m voice_ordering train
```

Training saves the model and validation metrics in `artifacts/crf/`.
Keep `model.crfsuite` and `model.features.json` together.

## Test

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
```

Try an order:

```bash
python -m voice_ordering order --menu menus/demo.json --text "two large pizzas with extra cheese and no onions"
python -m voice_ordering order --menu menus/demo.json --text "one cheeseburger without onions and two large fries"
python -m voice_ordering order --menu menus/demo.json --text "two turkey sandwiches with extra cheese and no mayo"
python -m voice_ordering order --menu menus/demo.json --text "can i have a 1 burger uh no make it 2 bugers and a large fry"
python -m voice_ordering order --menu menus/demo.json --text "one burger start over two large pizzas"
```

Use `--menu path/to/menu.json` to test another menu in the same format.

Evaluate the model on the validation dataset:

```bash
python -m voice_ordering evaluate
```

Validation combines held-out synthetic examples and human PIZZA development examples in `data/processed/validation.jsonl`.
The model target is at least 80% exact label-sequence accuracy: every token label in an example must be correct.
Results are saved to `artifacts/crf/metrics.json` and predictions to `artifacts/crf/validation_predictions.jsonl`.
