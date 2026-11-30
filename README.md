# Voice Ordering with Configurable Menus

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

## Fine-tune BERT

Run the same `download`, `prepare`, and `verify-data` commands from Setup,
then install the BERT dependencies and train:

```bash
python -m pip install -r requirements-bert.txt
python -m voice_ordering train-bert
```

The checkpoint starts from `google-bert/bert-base-uncased`. Training uses the
same `train.jsonl`, `validation.jsonl`, and BIO labels as CRF. Each word is
scored once, even if BERT splits it into several subwords. The validation
entity micro-F1 selects the saved checkpoint. On a CUDA GPU, add `--fp16`
for mixed precision. If a GPU runs out of memory, lower `--batch-size`.

For Colab, open [the BERT notebook](notebooks/train_bert.ipynb), choose a GPU,
and make this checkout available under `/content/voice-ordering-bert`.
The notebook has the same training and evaluation commands.

Training saves the checkpoint and tokenizer under `artifacts/bert/model/`.
The same output directory also contains `metrics.json`,
`validation_predictions.jsonl`, and `metadata.json`.

```bash
python -m voice_ordering order --backend bert --menu menus/demo.json \
  --text "one cheeseburger without onions and two large fries"

python -m voice_ordering batch-predict --backend bert --input data/order_dev.jsonl \
  --output artifacts/bert/order_dev_predictions.jsonl
python -m voice_ordering evaluate-orders --menu menus/demo.json \
  --predictions artifacts/bert/order_dev_predictions.jsonl \
  --output artifacts/bert/order_dev_metrics.json
```


