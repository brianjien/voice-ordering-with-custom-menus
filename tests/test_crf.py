"""Test CRF data, training, and scoring."""

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from voice_ordering.crf import augment_training, load_model, predict, train
from voice_ordering.data import align_slots, convert, convert_pizza, sample_pizza, split_templates, template_key
from voice_ordering.evaluation import evaluate, evaluate_records, validate_examples
from voice_ordering.synthetic import generate
from voice_ordering.text import FeatureExtractor, build_lexicon, build_lexicon_counts, tokenize


class CRFTests(unittest.TestCase):
    def test_annotations_and_splits(self):
        cases = [
            (convert, {"SRC": "two turkey sandwiches", "TOPALIAS": "(SANDWICH_ORDER (NUMBER two) (BASE_SANDWICH turkey))"}, ["B-NUMBER", "B-ITEM", "I-ITEM"]),
            (convert_pizza, {"dev.SRC": "one large pizza with no extra cheese", "dev.TOP": "(ORDER (PIZZAORDER (NUMBER one) (SIZE large) pizza with no (NOT (COMPLEX_TOPPING (QUANTITY extra) (TOPPING cheese)))))"}, ["B-NUMBER", "B-SIZE", "B-ITEM", "O", "O", "B-NOT_MODIFIER", "B-TOPPING"]),
        ]
        for converter, row, tags in cases:
            with self.subTest(text=row):
                result = converter(row, "dev", "test")
                self.assertEqual(result["tags"], tags)
                validate_examples([result])
        for tokens, slots in [(["beans"], [("TOPPING", ["black", "beans"])]), (["beans", "and", "beans"], [("TOPPING", ["beans"])])]:
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                align_slots(tokens, slots)
        rows = generate(per_domain=16)
        validate_examples(rows)
        self.assertEqual(rows, generate(per_domain=16))
        first, second = split_templates(rows)
        self.assertFalse({template_key(row) for row in first} & {template_key(row) for row in second})
        self.assertEqual((first, second), split_templates(rows))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("train.json", "".join(json.dumps({"index": i}) + "\n" for i in range(100)))
            sample = sample_pizza(path, limit=10)
            self.assertEqual(sample, sample_pizza(path, limit=10))
            self.assertEqual(len({index for index, _ in sample}), 10)

    def test_features_and_saved_model(self):
        rows = [convert({"SRC": f"{count} burritos with {food}", "TOPALIAS": f"(BURRITO_ORDER (NUMBER {count}) (MAIN_FILLING {food}))"}, "test/train", str(i)) for i, (count, food) in enumerate([("one", "chicken"), ("two", "pork"), ("three", "steak"), ("four", "tofu")])]
        lexicon = build_lexicon(rows)
        self.assertNotIn("pizza", lexicon)
        self.assertNotIn("pizza", build_lexicon_counts(rows))
        features = FeatureExtractor({"black bean": ["TOPPING"]})(["no", "black", "beans"])
        self.assertTrue(features[2]["phrase:TOPPING:inside:2"])
        self.assertEqual(features[2]["negation_cue"], "no")
        self.assertTrue(features[2]["field_negated:TOPPING"])
        contextual = FeatureExtractor({"ham": ["ITEM", "TOPPING"], "pizza": ["ITEM"]}, counts={"ham": {"ITEM": 1, "TOPPING": 3}})(["ham", "pizza"])
        self.assertEqual(contextual[0]["field_prior:TOPPING"], 0.75)
        self.assertTrue(contextual[0]["field_head:TOPPING:pizza"])
        rows.append(convert_pizza({"train.SRC": "one thin crust pizza", "train.TOP": "(ORDER (PIZZAORDER (NUMBER one) (STYLE thin crust) pizza))"}, "train", "style"))
        augmented = augment_training(rows)
        validate_examples(augmented)
        self.assertEqual(rows, augmented[:len(rows)])
        self.assertTrue(any("B-NOT_STYLE" in row["tags"] for row in augmented))
        self.assertEqual(augmented, augment_training(rows))
        self.assertEqual(augment_training(rows, augmented[len(rows):]), rows)
        scoped = FeatureExtractor({"thin crust": ["STYLE"], "extra": ["MODIFIER"]}, version=4)
        self.assertTrue(scoped(tokenize("pizza without uh thin crust"))[3]["phrase_polarity:STYLE:B:negative"])
        self.assertTrue(scoped(tokenize("pizza with uh thin crust"))[3]["phrase_polarity:STYLE:B:positive"])
        self.assertTrue(scoped(tokenize("no uh extra cheese"))[2]["field_negated:MODIFIER"])
        with tempfile.TemporaryDirectory() as temporary:
            report = train(rows, rows[:1], temporary, max_iterations=30, rare_weight=2)
            self.assertGreater(report["entity_micro"]["f1"], 0.9)
            metadata = json.loads((Path(temporary) / "metadata.json").read_text())
            self.assertEqual(metadata["train_examples"], 5)
            self.assertEqual(metadata["fit_examples"], 6)
            model = load_model(Path(temporary) / "model.crfsuite")
            text = "  two burritos with pork!"
            result = predict(model, text)
            self.assertEqual(result["tokens"], tokenize(text))
            for entity in result["entities"]:
                self.assertEqual(entity["text"], text[entity["start"]:entity["end"]])
            self.assertEqual(predict(model, "")["entities"], [])
            (Path(temporary) / "model.features.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_model(Path(temporary) / "model.crfsuite")
        with tempfile.TemporaryDirectory() as temporary:
            train(rows, rows[:1], temporary, max_iterations=30, augment=True)
            model = load_model(Path(temporary) / "model.crfsuite")
            self.assertEqual(model.extractor.version, 4)
            self.assertEqual(len(model.tag(tokenize("one pizza without thin crust"))), 5)

    def test_prediction_scoring(self):
        self.assertEqual(evaluate([["B-TOPPING", "I-TOPPING"]], [["B-TOPPING", "O"]])["entity_micro"]["f1"], 0)
        gold = [{"id": "a", "tokens": ["pizza"], "tags": ["B-ITEM"], "source": "pizza/dev"}]
        good = {"id": "a", "tokens": ["pizza"], "predicted": ["B-ITEM"]}
        self.assertEqual(evaluate_records(gold, [good])["entity_micro"]["f1"], 1)
        combined = evaluate_records(gold + [{"id": "b", "tokens": ["two", "pizzas"], "tags": ["B-NUMBER", "B-ITEM"]}], [good, {"id": "b", "tokens": ["two", "pizzas"], "predicted": ["O", "B-ITEM"]}])
        self.assertEqual(combined["examples"], 2)
        self.assertEqual(combined["exact_tag_sequence_accuracy"], 0.5)
        self.assertAlmostEqual(combined["entity_micro"]["f1"], 0.8)
        self.assertFalse(combined["target_met"])
        self.assertNotIn("by_domain", combined)
        for bad in [[], [good, good], [{**good, "tokens": ["changed"]}], [{**good, "predicted": []}]]:
            with self.subTest(predictions=bad), self.assertRaises(ValueError):
                evaluate_records(gold, bad)
