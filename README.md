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

See [Custom Menus](#custom-menus) for a BERT example using a different menu.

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

## Custom Menus

Use `--menu` to choose a restaurant menu for the same trained model. The
[McDonald's sample menu](menus/mcdonalds.json) includes five items, aliases,
and example sizes and customizations for local testing. 

From the project root, use the trained BERT checkpoint to try this order.

```bash
.venv/bin/python -m voice_ordering order --backend bert \
  --menu menus/mcdonalds.json \
  --text "one Big Mac without pickles and two large french fries"
```

The result contains one Big Mac without pickles and two large fries.
`needs_clarification` is `false` and `issues` is empty.

Result:
```bash
{
  "menu_id": "mcdonalds-us-sample",
  "lines": [
    {
      "menu_item_id": "big_mac",
      "quantity": 1,
      "size": null,
      "customizations": [
        {
          "option_id": "pickle",
          "action": "remove"
        }
      ]
    },
    {
      "menu_item_id": "fries",
      "quantity": 2,
      "size": "large",
      "customizations": []
    }
  ],
  "needs_clarification": false,
  "issues": []
}
```