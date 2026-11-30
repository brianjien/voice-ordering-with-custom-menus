import importlib.util
from pathlib import Path
import tempfile
import unittest

from voice_ordering.bert import BERTTagger, encode_words, train, word_sequences
from voice_ordering.data import read_jsonl, write_jsonl
from voice_ordering.schema import LABEL2ID


class BERTTests(unittest.TestCase):
    def test_encode_words_keeps_one_label_for_a_split_word(self):
        class Encoding(dict):
            def word_ids(self):
                return [None, 0, 1, 1, None]

        def tokenizer(tokens, *, is_split_into_words, truncation):
            self.assertEqual(tokens, ["one", "cheeseburger"])
            self.assertTrue(is_split_into_words)
            self.assertFalse(truncation)
            return Encoding(input_ids=[2, 5, 7, 8, 3])

        features, positions = encode_words(
            tokenizer, ["one", "cheeseburger"], 5, ["B-NUMBER", "B-ITEM"]
        )
        self.assertEqual(positions, [1, 2])
        self.assertEqual(
            features["labels"], [-100, LABEL2ID["B-NUMBER"], LABEL2ID["B-ITEM"], -100, -100]
        )
        with self.assertRaises(ValueError):
            encode_words(tokenizer, ["one", "cheeseburger"], 4)

    def test_validation_ignores_special_tokens_subwords_and_padding(self):
        predictions, references = word_sequences(
            [[0, LABEL2ID["B-ITEM"], 0, 0, -100]],
            [[-100, LABEL2ID["B-ITEM"], -100, -100, -100]],
        )
        self.assertEqual(predictions, [["B-ITEM"]])
        self.assertEqual(references, predictions)

    @unittest.skipUnless(
        all(importlib.util.find_spec(module) for module in ("torch", "transformers", "accelerate")),
        "Install requirements-bert.txt for the BERT training test",
    )
    def test_tiny_bert_trains_and_reloads_with_word_alignment(self):
        from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "pretrained"
            checkpoint.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "one", "two", "cheese", "##burger", "fries"]
            vocab_file = checkpoint / "vocab.txt"
            vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True, model_max_length=32)
            tokenizer.save_pretrained(checkpoint)
            BertForTokenClassification(BertConfig(
                vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                num_labels=len(LABEL2ID),
            )).save_pretrained(checkpoint)
            words, tags = ["one", "cheeseburger"], ["B-NUMBER", "B-ITEM"]
            _, positions = encode_words(tokenizer, words, 32, tags)
            self.assertEqual(positions, [1, 2])

            train_path, dev_path = root / "train.jsonl", root / "validation.jsonl"
            write_jsonl(train_path, [{"id": "train-1", "tokens": words, "tags": tags}])
            write_jsonl(dev_path, [
                {"id": "val-1", "tokens": ["two", "fries"], "tags": tags},
                {"id": "val-2", "tokens": ["fries"], "tags": ["B-ITEM"]},
            ])
            output = root / "output"
            report = train(train_path, dev_path, output, checkpoint, 1, 2, 2e-5, 42, cpu=True)
            self.assertEqual(report["examples"], 2)
            tagger = BERTTagger(output / "model")
            guesses = tagger.tag_batch([["two", "fries"], [], ["fries"]])
            records = read_jsonl(output / "validation_predictions.jsonl")
            self.assertEqual(guesses, [records[0]["predicted"], [], records[1]["predicted"]])
