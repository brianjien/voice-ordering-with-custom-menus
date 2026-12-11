import copy
import unittest
from pathlib import Path

from voice_ordering.data import read_jsonl
from voice_ordering.menu import Menu
from voice_ordering.order_evaluation import canonical_order, evaluate_orders
from voice_ordering.orders import structure_order
from voice_ordering.text import tokenize

ROOT = Path(__file__).resolve().parents[1]


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.menu = Menu.load(ROOT / "menus/demo.json")

    def parse(self, text, labels=None, menu=None):
        tokens = tokenize(text)
        tags = [(labels or {}).get(word, "O") for word in tokens]
        return structure_order(tokens, tags, menu or self.menu)

    def test_reference_orders(self):
        for row in read_jsonl(ROOT / "data/order_dev.jsonl"):
            with self.subTest(text=row["text"]):
                result = self.parse(row["text"])
                self.assertFalse(result["needs_clarification"], result["issues"])
                self.assertEqual(canonical_order(result["lines"]), canonical_order(row["lines"]))
        for text, labels in [("one large pizza", {"large": "B-ITEM"}), ("one pizza with onions", {"onions": "B-ITEM"}), ("one pepperoni and ham pizza", {"pepperoni": "B-ITEM", "and": "I-ITEM", "ham": "I-ITEM"})]:
            with self.subTest(text=text):
                self.assertFalse(self.parse(text, labels)["needs_clarification"])
        result = self.parse("one burger with two large fries")
        self.assertEqual([line["quantity"] for line in result["lines"]], [1, 2])
        self.assertFalse(result["needs_clarification"], result["issues"])
        result = self.parse("one pizza without onions or peppers and one burger")
        self.assertFalse(result["needs_clarification"], result["issues"])
        self.assertEqual([option["action"] for option in result["lines"][0]["customizations"]], ["remove", "remove"])
        for text in ("May I please have one burger", "Hi sir, we will have one burger", "Let me read it. One burger"):
            with self.subTest(text=text):
                self.assertFalse(self.parse(text)["needs_clarification"])
        result = self.parse("one burger I don't want onions and a large fry")
        self.assertFalse(result["needs_clarification"], result["issues"])
        self.assertEqual(result["lines"][0]["customizations"], [{"option_id": "onion", "action": "remove"}])
        result = self.parse("one burger I don't want extra cheese")
        self.assertFalse(result["needs_clarification"], result["issues"])
        self.assertEqual(result["lines"][0]["customizations"], [{"option_id": "cheese", "action": "add", "amount": "regular"}])

    def test_spoken_menu_names(self):
        names = [("mac", "Smoked Mac & Cheese"), ("lox", "Lox Bagel"), ("pepper", "Jalapeño Burger"),
                 ("mild", "Thai Green Curry (Mild)"), ("spicy", "Thai Green Curry (Spicy)"),
                 ("cake", "Chocolate Lava Cake"), ("plain", "Cheese Pizza"), ("three", "Three Cheese Pizza"),
                 ("small", "Cheeseburger (Small)"), ("large", "Cheeseburger (Large)")]
        menu = Menu({"id": "spoken", "items": [{"id": key, "name": name} for key, name in names]})
        for text, expected in [("smoked mac and cheese", "mac"), ("lox, bagel", "lox"), ("jalapeno burger", "pepper"),
                               ("mild green curry", "mild"), ("lava cake", "cake"), ("cheese-pizza", "plain"),
                               ("small cheeseburger", "small")]:
            with self.subTest(text=text):
                result = self.parse("one " + text, menu=menu)
                self.assertFalse(result["needs_clarification"], result["issues"])
                self.assertEqual([line["menu_item_id"] for line in result["lines"]], [expected])
        for text in ("green curry", "cheeseburger"):
            self.assertIn("ambiguous_item", {issue["code"] for issue in self.parse(text, menu=menu)["issues"]})
        split = Menu({"id": "split", "items": [{"id": word, "name": word} for word in ("pizza", "salad", "pizza salad")]})
        self.assertEqual([line["menu_item_id"] for line in self.parse("pizza, salad", menu=split)["lines"]], ["pizza", "salad"])
        self.assertEqual([line["menu_item_id"] for line in self.parse("pizza salad", menu=split)["lines"]], ["pizza salad"])
        diet = Menu({"id": "diet", "items": [{"id": "vegan", "name": "Vegan Cheese Pizza"}]})
        self.assertTrue(self.parse("cheese pizza", menu=diet)["needs_clarification"])

    def test_quantities(self):
        cases = [
            ("three large pizzas with a mushroom", ["a"], [3], "mushroom"),
            ("a pizza with an onion", ["an"], [1], "onion"),
            *[(f"three large pizzas thanks! and also {phrase}", phrase.split()[:-1], [3, count], None)
              for phrase, count in [("another pizza", 1), ("another one pizza", 1), ("another two pizzas", 2), ("another 2 pizzas", 2)]],
        ]
        for text, words, counts, option in cases:
            for labels in ({}, dict.fromkeys(words, "B-NUMBER")):
                with self.subTest(text=text, labels=labels):
                    result = self.parse(text, labels)
                    self.assertFalse(result["needs_clarification"], result["issues"])
                    self.assertEqual([line["quantity"] for line in result["lines"]], counts)
                    if option:
                        self.assertEqual(result["lines"][0]["customizations"], [{"option_id": option, "action": "add"}])

    def test_invalid_requests(self):
        cases = [
            ("one milkshake", {}, "unavailable_item"),
            ("one pizza with bacon", {}, "unavailable_customization"),
            ("one giant pizza", {"giant": "B-SIZE"}, "unsupported_size"),
            ("one pizza with garlic", {"garlic": "B-TOPPING"}, "unsupported_customization"),
            ("one sushi", {"sushi": "B-ITEM"}, "unknown_item"),
            ("zero pizzas", {}, "invalid_quantity"),
            ("-1 burgers", {}, "invalid_quantity"),
            ("pizza with two cheeses", {}, "invalid_quantity"),
            ("pizza with no onions and add onions", {}, "conflicting_customization"),
            ("pizza with extra ham", {}, "unsupported_amount"),
            ("pizza or burger", {}, "alternative_items"),
            ("pizza with ham or pepperoni", {}, "alternative_customizations"),
            ("pizza and burger both without onions", {}, "ambiguous_shared_details"),
            ("burger and sushi", {}, "unrecognized_text"),
            ("some pizzas", {}, "unrecognized_text"),
            ("pizza without", {}, "incomplete_customization"),
            ("burger with", {}, "incomplete_customization"),
            ("no burgers", {}, "incomplete_customization"),
            ("pizza thin crust and not thin crust", {}, "conflicting_style"),
            ("one cheeseberger", {"cheeseberger": "B-ITEM"}, "unknown_item"),
            ("pizza and", {}, "incomplete_request"),
            ("one burger actually", {}, "incomplete_correction"),
            ("one burger no make it zero", {}, "invalid_quantity"),
            ("burger and fries actually two", {}, "ambiguous_correction"),
            ("uh two large", {}, "no_items_recognized"),
            ("pizza with uh", {}, "incomplete_customization"),
            ("pizza and um", {}, "incomplete_request"),
            ("can i have no burgers", {}, "incomplete_customization"),
            ("burger cancel the pizza", {}, "ambiguous_correction"),
            ("burger actually sushi", {"sushi": "B-ITEM"}, "unknown_item"),
            ("pizza with mushrooms actually with garlic", {"garlic": "B-TOPPING"}, "unsupported_customization"),
            ("two small pizzas and one large pizza change pizza to two", {}, "ambiguous_correction"),
            ("burger start over", {}, "no_items_recognized"),
            ("burger make it two three", {}, "invalid_quantity"),
            ("pizza with ham and cheese actually light", {}, "ambiguous_correction"),
            ("burger with onions and ketchup actually pickles", {}, "ambiguous_correction"),
            ("burger and no fries", {}, "incomplete_customization"),
            ("five burgers and a coke cancel two burgers", {}, "ambiguous_correction"),
            ("one pizza and another two three pizzas", {}, "invalid_quantity"),
            ("I don't want a burger with onions", {}, "negated_item_request"),
            ("I do not want a burger", {}, "negated_item_request"),
            ("one pizza and I don't want a burger with onions", {}, "negated_item_request"),
            ("one burger I don't want two fries", {}, "negated_item_request"),
            ("I will not order a burger with onions", {}, "negated_item_request"),
            ("I won't have a burger", {}, "negated_item_request"),
            ("one burger. I would like a burger", {}, "ambiguous_repeated_item"),
            ("one burger, one burger", {}, "ambiguous_repeated_item"),
        ]
        for text, labels, code in cases:
            with self.subTest(text=text):
                result = self.parse(text, labels)
                self.assertTrue(result["needs_clarification"])
                self.assertIn(code, {issue["code"] for issue in result["issues"]})

    def test_custom_menus(self):
        menu = Menu({"id": "new", "items": [{"id": "comet", "name": "comet melt", "aliases": ["comet"], "sizes": ["small", "large"], "default_size": "small", "customizations": [{"id": "sauce", "name": "moon sauce"}]}]})
        for text in ("two large comet melts without moon sauce", "uh one small comet melt no make it two large comet melts without moon sauce"):
            with self.subTest(text=text):
                result = self.parse(text, menu=menu)
                self.assertFalse(result["needs_clarification"], result["issues"])
                self.assertEqual(result["lines"][0], {"menu_item_id": "comet", "quantity": 2, "size": "large", "customizations": [{"option_id": "sauce", "action": "remove"}]})
        ambiguous = Menu({"id": "other", "items": [{"id": "a", "name": "red burger", "aliases": ["burger"]}, {"id": "b", "name": "blue burger", "aliases": ["burger"]}]})
        result = self.parse("one burger", menu=ambiguous)
        self.assertIsNone(result["lines"][0]["menu_item_id"])
        self.assertEqual(result["issues"][0]["code"], "ambiguous_item")
        menu.items[0]["default_size"] = None
        self.assertIn("missing_size", {issue["code"] for issue in self.parse("comet", menu=menu)["issues"]})
        menu.items[0]["sizes"][1]["available"] = False
        self.assertIn("unavailable_size", {issue["code"] for issue in self.parse("large comet", menu=menu)["issues"]})

    def test_menu_validation(self):
        for data in [{}, {"id": "x", "items": []}, {"id": "x", "items": [{"id": "x"}, {"id": "x"}]}, {"id": "x", "items": [{"id": "x", "default_size": "large"}]}]:
            with self.subTest(menu=data), self.assertRaises(ValueError):
                Menu(data)

    def test_order_metric(self):
        rows = read_jsonl(ROOT / "data/order_dev.jsonl")[:2]
        predictions = [{"id": row["id"], "tokens": tokenize(row["text"]), "predicted": ["O"] * len(tokenize(row["text"]))} for row in rows]
        self.assertEqual(evaluate_orders(rows, self.menu, predictions=predictions)["exact_order_accuracy"], 1)
        wrong = copy.deepcopy(rows)
        wrong[0]["lines"][0]["quantity"] = 3
        self.assertEqual(evaluate_orders(wrong, self.menu, predictions=predictions)["exact_order_accuracy"], 0.5)
        self.assertEqual(canonical_order(rows[1]["lines"]), canonical_order(list(reversed(rows[1]["lines"]))))
        wrong = copy.deepcopy(rows)
        wrong[1]["lines"][1]["customizations"] = wrong[1]["lines"][0]["customizations"]
        wrong[1]["lines"][0]["customizations"] = []
        self.assertEqual(evaluate_orders(wrong, self.menu, predictions=predictions)["exact_order_accuracy"], 0.5)
        with self.assertRaises(ValueError):
            evaluate_orders(rows, self.menu, predictions=predictions[:1])
