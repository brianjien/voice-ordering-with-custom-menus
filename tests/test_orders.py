import copy
import unittest
from pathlib import Path

from voice_ordering.data import read_jsonl
from voice_ordering.menu import Menu
from voice_ordering.order_evaluation import canonical_order, evaluate_orders
from voice_ordering.orders import structure_order
from voice_ordering.text import tokenize
from voice_ordering.conversation import OrderSession
from types import SimpleNamespace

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
                self.assertEqual(result["needs_clarification"], row["needs_clarification"], result["issues"])
                self.assertEqual(canonical_order(result["lines"]), canonical_order(row["lines"]))
        for text, labels in [("one large pizza", {"large": "B-ITEM"}), ("one large pizza with onions", {"onions": "B-ITEM"}), ("one large pepperoni and ham pizza", {"pepperoni": "B-ITEM", "and": "I-ITEM", "ham": "I-ITEM"})]:
            with self.subTest(text=text):
                self.assertFalse(self.parse(text, labels)["needs_clarification"])
        result = self.parse("one burger with two large fries")
        self.assertEqual([line["quantity"] for line in result["lines"]], [1, 2])
        self.assertFalse(result["needs_clarification"], result["issues"])
        result = self.parse("one large pizza without onions or peppers and one burger")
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
            self.assertIn("missing_variant", {issue["code"] for issue in self.parse(text, menu=menu)["issues"]})
        split = Menu({"id": "split", "items": [{"id": word, "name": word} for word in ("pizza", "salad", "pizza salad")]})
        self.assertEqual([line["menu_item_id"] for line in self.parse("pizza, salad", menu=split)["lines"]], ["pizza", "salad"])
        self.assertEqual([line["menu_item_id"] for line in self.parse("pizza salad", menu=split)["lines"]], ["pizza salad"])
        diet = Menu({"id": "diet", "items": [{"id": "vegan", "name": "Vegan Cheese Pizza"}]})
        self.assertTrue(self.parse("cheese pizza", menu=diet)["needs_clarification"])
        burgers = Menu({"id": "burgers", "items": [{"id": "classic", "name": "Classic Burger"},
                                                   {"id": "regular", "name": "Regular Burger"}]})
        self.assertEqual(self.parse("regular burger", menu=burgers)["lines"][0]["menu_item_id"], "regular")
        aliases = Menu({"id": "aliases", "items": ["Classic Burger", "Fettuccine Alfredo", "Veggie Pizza", "BLT"]})
        for spoken, expected in [("regular burger", "Classic Burger"), ("creamy pasta", "Fettuccine Alfredo"),
                                 ("garden pizza", "Veggie Pizza"), ("bacon sandwich", "BLT")]:
            with self.subTest(spoken=spoken):
                self.assertEqual(self.parse(spoken, menu=aliases)["lines"][0]["menu_item_id"], expected)
        pasta = Menu({"id": "pasta", "items": ["Penne Marinara"]})
        self.assertEqual(self.parse("Penne, Penne Marinara", menu=pasta)["lines"][0]["menu_item_id"], "Penne Marinara")
        self.assertFalse(self.parse("Penne, Penne Marinara", menu=pasta)["needs_clarification"])

    def test_short_names_and_temperature_replies(self):
        menu = Menu({"id": "short", "items": [
            {"id": "hot", "name": "Chai Tea (Hot)"},
            {"id": "iced", "name": "Chai Tea (Iced)"},
            {"id": "chicken", "name": "Grilled Chicken Breast"},
            {"id": "cuban", "name": "Cuban Sandwich"},
        ]})
        for labels in ({}, {"grilled": "B-TOPPING", "chicken": "I-TOPPING"}):
            result = self.parse("grilled chicken and cubano is what I need", labels, menu)
            self.assertEqual([line["menu_item_id"] for line in result["lines"]], ["chicken", "cuban"])
            self.assertFalse(result["needs_clarification"], result["issues"])
        for text in ("chai tea", "chai tea for my friends"):
            result = self.parse(text, menu=menu)
            self.assertEqual([q["field"] for q in result["clarifications"]], ["temperature"])
            self.assertIsNone(result["lines"][0]["menu_item_id"])
        session = OrderSession(menu)
        tagger = SimpleNamespace(tag=lambda tokens: ["O"] * len(tokens))
        session.process("chai tea", tagger)
        self.assertEqual(session.process("iced", tagger)["lines"][0]["menu_item_id"], "iced")
        competing = Menu({"id": "competing", "items": ["Grilled Chicken Breast", "Grilled Chicken Sandwich"]})
        self.assertIsNone(self.parse("grilled chicken", menu=competing)["lines"][0]["menu_item_id"])
        dietary = Menu({"id": "dietary", "items": ["Gluten Free Chicken Sandwich"]})
        self.assertTrue(self.parse("chicken sandwich", menu=dietary)["needs_clarification"])
        for text in ("grilled chicken without peanuts", "grilled chicken for my friend with an allergy"):
            self.assertTrue(self.parse(text, menu=menu)["needs_clarification"])

    def test_partial_restatements_and_dish_choices(self):
        menu = Menu({"id": "repairs", "items": ["Clam Chowder Bowl", "Red Curry", "Avocado Toast",
                                                         "Pulled Pork Sandwich", "Pulled Pork Plate"]})
        for text, expected in (("Chowder. Clam chowder bowl.", "Clam Chowder Bowl"),
                               ("Red curry. red", "Red Curry"), ("avo toast", "Avocado Toast")):
            result = self.parse(text, menu=menu)
            self.assertEqual([line["menu_item_id"] for line in result["lines"]], [expected])
            self.assertFalse(result["needs_clarification"], result["issues"])
        session = OrderSession(menu)
        tagger = SimpleNamespace(tag=lambda words: ["O"] * len(words))
        result = session.process("pulled pork", tagger)
        self.assertIsNone(result["lines"][0]["menu_item_id"])
        self.assertEqual(set(result["clarifications"][0]["choices"]), {"Pulled Pork Sandwich", "Pulled Pork Plate"})
        self.assertEqual(session.process("Pulled Pork Plate", tagger)["lines"][0]["menu_item_id"], "Pulled Pork Plate")
        for text in ("red curry without curry", "red curry and curry", "red curry. red sauce"):
            self.assertTrue(self.parse(text, menu=menu)["needs_clarification"])
        self.assertEqual(self.parse("two. red curry", menu=menu)["lines"][0]["quantity"], 2)
        result = self.parse("red curry and one red curry", menu=menu)
        self.assertEqual(len(result["lines"]), 2)
        for text in ("Mmhmm, one burger", "This is our burger", "It's a burger"):
            result = self.parse(text)
            self.assertFalse(result["needs_clarification"], result["issues"])
            self.assertTrue(result["ignored_spans"])
        self.assertTrue(self.parse("It's a burger without peanuts")["needs_clarification"])

    def test_unresolved_request_questions(self):
        menu = Menu({"id": "questions", "items": [{"id": "pizza", "name": "Pizza", "sizes": ["small", "large"]}]})
        result = self.parse("one pizza with moon sauce", menu=menu)
        self.assertEqual(result["lines"][0]["menu_item_id"], "pizza")
        self.assertEqual(result["lines"][0]["size"], "not mentioned")
        self.assertTrue(any(q["field"] == "size" for q in result["clarifications"]))
        unresolved = [q for q in result["clarifications"] if q["field"] == "unresolved_request"]
        self.assertTrue(any("moon sauce" in q["requested_text"] for q in unresolved))
        self.assertTrue(result["needs_clarification"])
        result = self.parse("pizza without", menu=menu)
        self.assertTrue(any("without" in q["question"] for q in result["clarifications"]))
        result = self.parse("one zorb", menu=menu)
        self.assertFalse(result["lines"])
        self.assertIn("zorb", result["clarifications"][0]["question"])
        result = self.parse("I'm going to need one large pizza", menu=menu)
        self.assertFalse(result["needs_clarification"], result["issues"])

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
                    self.assertTrue(all(issue["code"] == "missing_size" for issue in result["issues"]), result["issues"])
                    self.assertEqual([line["quantity"] for line in result["lines"]], counts)
                    if option:
                        self.assertEqual(result["lines"][0]["customizations"], [{"option_id": option, "action": "add"}])

        menu = Menu({"id": "asr", "items": ["BBQ Bacon Burger", "Carnitas Tacos", "Drunken Noodles"]})
        noisy = self.parse("okay 42 can I have uh BBQ Bacon Burger", menu=menu)
        self.assertIsNone(noisy["lines"][0]["quantity"])
        self.assertIn("invalid_quantity", {issue["code"] for issue in noisy["issues"]})
        self.assertIn("How many would you like?", [question["question"] for question in noisy["clarifications"]])
        for text, item in [("En Carnitas Tacos", "Carnitas Tacos"),
                           ("and his Drunken Noodles", "Drunken Noodles")]:
            parsed = self.parse(text, menu=menu)
            self.assertEqual(parsed["lines"][0]["menu_item_id"], item)
            self.assertFalse(parsed["needs_clarification"], parsed["issues"])
        self.assertIn("unrecognized_text", {issue["code"] for issue in
                      self.parse("Why can't I get Carnitas Tacos", menu=menu)["issues"]})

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
            ("some pizzas", {}, "missing_quantity"),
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

    def test_missing_required_fields(self):
        result = self.parse("one pizza")
        self.assertEqual(result["lines"][0]["size"], "not mentioned")
        self.assertEqual(result["clarifications"][0]["question"], "Which size would you like?")
        self.assertFalse(self.parse("one burger")["needs_clarification"])
        menu = Menu({"id": "required", "items": [{"id": "sandwich", "name": "sandwich",
                     "required_fields": ["quantity", "style"], "styles": ["toasted", "cold"],
                     "option_groups": [{"id": "bread", "required": True, "choices": ["wheat", "white"]}]}]})
        result = self.parse("sandwich", menu=menu)
        self.assertEqual({q["field"] for q in result["clarifications"]}, {"quantity", "style", "bread"})
        self.assertEqual(result["lines"][0]["options"]["bread"], "not mentioned")
        filled = self.parse("two toasted sandwiches with wheat", menu=menu)
        self.assertFalse(filled["needs_clarification"], filled["issues"])
        self.assertEqual(filled["lines"][0]["options"], {"bread": "wheat"})
        conflict = self.parse("two toasted sandwiches with wheat and white", menu=menu)
        self.assertIn("conflicting_option", {i["code"] for i in conflict["issues"]})
        for text in ("two toasted sandwiches with wheat actually white", "two toasted sandwiches with wheat no make it white", "two toasted sandwiches with wheat change bread to white"):
            changed = self.parse(text, menu=menu)
            self.assertFalse(changed["needs_clarification"], changed["issues"])
            self.assertEqual(changed["lines"][0]["options"]["bread"], "white")
        excluded = self.parse("two toasted sandwiches without wheat", menu=menu)
        self.assertEqual(excluded["lines"][0]["options"]["bread"], "not mentioned")
        self.assertIn("bread", {q["field"] for q in excluded["clarifications"]})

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

    def test_conversation_spans_and_intents(self):
        expected = canonical_order(self.parse("one burger without onions")["lines"])
        for text in ["Hi, how are you today? One burger without onions. I will pay by card. Thank you.",
                     "one burger without onions. I have twenty dollars cash.",
                     "one burger without onions. Sorry my car is loud.",
                     "one burger without onions. Can I pay with cash for the pizza?"]:
            result = self.parse(text)
            self.assertFalse(result["needs_clarification"], result["issues"])
            self.assertEqual(canonical_order(result["lines"]), expected)
            self.assertTrue(result["ignored_spans"])
        for text, status in [("Can I pay half with cash and half with card?", "non_order"),
                             ("Thanks. Have a nice day.", "non_order"),
                             ("Do you have pizza?", "menu_question"),
                             ("two large please", "needs_context")]:
            result = self.parse(text)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["lines"], [])
        query = self.parse("one burger and do you have fries?")
        self.assertEqual([line["menu_item_id"] for line in query["lines"]], ["burger"])
        self.assertEqual(query["status"], "needs_response")
        self.assertEqual(query["responses"][0]["item_ids"], ["fries"])
        for text in ("one burger, my child cannot have peanuts", "one burger. I'll pay cash and one sushi", "all burgers"):
            self.assertTrue(self.parse(text)["needs_clarification"], text)
        referred = self.parse("one burger. Do you have fries? I'll have those.")
        self.assertIn("context_required", {issue["code"] for issue in referred["issues"]})
        historical = self.parse("I had two pizzas yesterday. Today I'd like one burger.")
        self.assertFalse(historical["needs_clarification"], historical["issues"])
        self.assertEqual([(line["menu_item_id"], line["quantity"]) for line in historical["lines"]], [("burger", 1)])
        allergy = self.parse("I had an allergic reaction to peanuts yesterday. One burger please.")
        self.assertTrue(allergy["needs_clarification"])

    def test_dialogue_session(self):
        tagger = SimpleNamespace(tag=lambda words: ["O"] * len(words))
        session = OrderSession(self.menu)
        session.process("one pizza", tagger)
        self.assertTrue(session.process("yes", tagger)["needs_clarification"])
        session = OrderSession(self.menu, session.state())
        self.assertTrue(session.process("not large", tagger)["needs_clarification"])
        session.process("large without onions", tagger)
        self.assertEqual(session.process("yes", tagger)["lines"][0]["customizations"], [{"option_id": "onion", "action": "remove"}])
        self.assertFalse(session.process("I'll have that", tagger)["needs_clarification"])
        order = session.process("make it two", tagger)
        self.assertEqual([(line["quantity"], line["size"]) for line in order["lines"]], [(2, "large")])
        session.process("and one burger with onions", tagger)
        before = canonical_order(session.process("I'll pay with cash", tagger)["lines"])
        self.assertEqual(canonical_order(session.process("thank you", tagger)["lines"]), before)
        changed = session.process("change burger to one burger without onions", tagger)
        self.assertFalse(changed["needs_clarification"], changed["issues"])
        self.assertEqual(changed["lines"][1]["customizations"], [{"option_id": "onion", "action": "remove"}])
        self.assertEqual(session.process("cancel the order", tagger)["lines"], [])
        self.assertEqual(session.state()["utterance"], "")
        session.process("one pizza", tagger)
        self.assertEqual(session.process("redo the order", tagger)["lines"], [])
        ambiguous = OrderSession(self.menu)
        ambiguous.process("one pizza and fries", tagger)
        pending = ambiguous.process("large", tagger)
        self.assertTrue(pending["needs_clarification"])
        self.assertTrue(all(line["size"] == "not mentioned" for line in pending["lines"]))
        named = ambiguous.process("large for the fries", tagger)
        self.assertEqual([line["size"] for line in named["lines"]], ["not mentioned", "large"])
        self.assertEqual([q["line"] for q in named["clarifications"]], [1])
        with self.assertRaises(ValueError):
            OrderSession(self.menu, {"menu_id": "different", "utterance": "one pizza"})

    def test_menu_question_followup_and_replacement(self):
        tagger = SimpleNamespace(tag=lambda words: ["O"] * len(words))
        session = OrderSession(self.menu)
        session.process("one burger. Do you have fries?", tagger)
        session = OrderSession(self.menu, session.state())
        order = session.process("I'll have those", tagger)
        self.assertEqual([line["menu_item_id"] for line in order["lines"]], ["burger", "fries"])
        session.process("large", tagger)
        order = session.process("actually instead of the burger, can I have a turkey sandwich?", tagger)
        self.assertFalse(order["needs_clarification"], order["issues"])
        self.assertEqual([line["menu_item_id"] for line in order["lines"]], ["turkey_sandwich", "fries"])
        session.process("do you have burgers or pizza?", tagger)
        order = session.process("I'll have that", tagger)
        self.assertEqual(order["status"], "needs_context")
        self.assertEqual([line["menu_item_id"] for line in order["lines"]], ["turkey_sandwich", "fries"])
        session = OrderSession(self.menu)
        session.process("some fries", tagger)
        session.process("two", tagger)
        order = session.process("large", tagger)
        self.assertEqual([(line["quantity"], line["size"]) for line in order["lines"]], [(2, "large")])
        self.assertFalse(order["needs_clarification"], order["issues"])
        order = self.parse("large fries, can I have two of them please?")
        self.assertEqual(order["lines"][0]["quantity"], 2)
        self.assertFalse(order["needs_clarification"], order["issues"])

    def test_variant_details(self):
        menu = Menu({"id": "variants", "items": [
            {"id": "mild", "name": "Green Curry (Mild)"}, {"id": "spicy", "name": "Green Curry (Spicy)"},
            {"id": "small", "name": "Cheeseburger (Small)", "customizations": ["onion"]},
            {"id": "large", "name": "Cheeseburger (Large)", "customizations": ["onion"]}]})
        for text, expected in [("green curry spice level mild", "mild"), ("cheeseburger size small", "small")]:
            result = self.parse(text, menu=menu)
            self.assertEqual(result["lines"][0]["menu_item_id"], expected)
            self.assertFalse(result["needs_clarification"], result["issues"])
        self.assertEqual(self.parse("cheeseburger", menu=menu)["clarifications"][0]["field"], "size")
        session = OrderSession(menu)
        tagger = SimpleNamespace(tag=lambda words: ["O"] * len(words))
        session.process("two cheeseburgers", tagger)
        session.process("make it three", tagger)
        self.assertIsNone(session.process("not small", tagger)["lines"][0]["menu_item_id"])
        result = session.process("small without onions", tagger)
        self.assertEqual([(line["menu_item_id"], line["quantity"]) for line in result["lines"]], [("small", 3)])
        self.assertEqual(result["lines"][0]["customizations"], [{"option_id": "onion", "action": "remove"}])
        self.assertFalse(result["needs_clarification"], result["issues"])
        split = self.parse("one burger. Double cheese", menu=Menu({"id": "split", "items": [
            {"id": "burger", "name": "burger", "customizations": ["cheese"]},
            {"id": "double", "name": "double burger"}]}))
        self.assertEqual([line["menu_item_id"] for line in split["lines"]], ["burger"])

        dishes = Menu({"id": "dishes", "items": ["penne marinara", "chicken fried rice", "thai fried rice"]})
        result = self.parse("a fried rice, a chicken fried rice please", menu=dishes)
        self.assertEqual([(line["menu_item_id"], line["quantity"]) for line in result["lines"]], [("chicken fried rice", 1)])
        self.assertFalse(result["needs_clarification"], result["issues"])
        uncertain = self.parse("Penny Marinara", menu=dishes)
        self.assertTrue(uncertain["needs_clarification"])
        self.assertFalse(uncertain["lines"])
        self.assertEqual(uncertain["clarifications"][0]["question"], "Did you mean penne marinara?")
        for reply, count in [("yes please", 2), ("no thanks", None)]:
            session = OrderSession(dishes)
            session.process("two Penny, Penny Marinara", tagger)
            result = OrderSession(dishes, session.state()).process(reply, tagger)
            self.assertEqual([(line["menu_item_id"], line["quantity"]) for line in result["lines"]],
                             [("penne marinara", count)] if count else [])
        for text in ("no Penny Marinara", "Penny Marinara without cheese", "Penny Marinara and pizza"):
            self.assertNotIn("confirm_item", [q["field"] for q in self.parse(text, menu=dishes)["clarifications"]])
        menu = Menu({"id": "pizza", "items": ["Four-Cheese Pizza (Small)", "Four-Cheese Pizza (Large)"]})
        self.assertEqual(self.parse("quattro formaggi", menu=menu)["clarifications"][0]["field"], "size")
        self.assertEqual(self.parse("two large quattro formaggi", menu=menu)["lines"][0]["quantity"], 2)
        self.assertEqual(self.parse("Quattro Famaghi", menu=menu)["clarifications"][0]["question"],
                         "Did you mean Four-Cheese Pizza?")
        variants = Menu({"id": "curry", "items": ["Palak Paneer (Mild)", "Palak Paneer (Spicy)"]})
        session = OrderSession(variants)
        self.assertEqual(session.process("Mild Palak Painter", tagger)["clarifications"][0]["confirmed_text"],
                         "mild Palak Paneer")
        self.assertEqual(session.process("yes", tagger)["lines"][0]["menu_item_id"], "Palak Paneer (Mild)")
        self.assertNotIn("confirm_item", [q["field"] for q in self.parse("no Quattro Famaghi", menu=menu)["clarifications"]])

    def test_food_and_serving_notes(self):
        order = self.parse("one burger without truffle aioli, to go")
        self.assertTrue(order["needs_clarification"])
        self.assertIn("without truffle aioli", [note["text"] for note in order["notes"] if note["requires_review"]])
        self.assertIn("takeout", [note["code"] for note in order["notes"]])
        order = self.parse("one burger, cut in half and a large fry in separate bags")
        self.assertEqual(order["status"], "ready")
        self.assertEqual([(note["code"], note["line"]) for note in order["notes"]],
                         [("cut_in_half", 1), ("separate_bags", None)])
        self.assertEqual(self.parse("I will pay cash. Thanks.")["notes"], [])
        pending = self.parse("two burgers and a...")
        self.assertTrue(pending["needs_clarification"])
        self.assertEqual(pending["lines"][0]["quantity"], 2)
        self.assertEqual(pending["clarifications"][0]["question"], "What else would you like?")
        order = self.parse("two, uh, yeah, two burgers. Can I get a turkey sub, aka a turkey sandwich?")
        self.assertFalse(order["needs_clarification"], order["issues"])
        self.assertEqual([(line["menu_item_id"], line["quantity"]) for line in order["lines"]],
                         [("burger", 2), ("turkey_sandwich", 1)])

        menu = Menu({"id": "variants", "items": [
            {"id": "small", "name": "Pizza (Small)"}, {"id": "large", "name": "Pizza (Large)"},
            {"id": "burger", "name": "Burger", "option_groups": [
                {"id": "sauce", "required": True, "choices": ["No Sauce", "BBQ Sauce"]}]}]})
        pending = self.parse("one pizza", menu=menu)
        self.assertTrue(pending["needs_clarification"])
        self.assertEqual(pending["notes"][0]["choices"], {"small": "Small", "large": "Large"})
        no_sauce = self.parse("one burger without sauce", menu=menu)
        self.assertEqual(no_sauce["status"], "ready")
        self.assertEqual(no_sauce["lines"][0]["options"], {"sauce": "No Sauce"})
        tagger = SimpleNamespace(tag=lambda words: ["O"] * len(words))
        session = OrderSession(self.menu)
        session.process("one pizza", tagger)
        session.process("to go", tagger)
        completed = OrderSession(self.menu, session.state()).process("large", tagger)
        self.assertEqual(completed["status"], "ready")
        self.assertEqual(completed["notes"][0]["code"], "takeout")

    def test_scoped_menu_details(self):
        toast = {"id": "toast", "name": "French Toast", "option_groups": [
            {"id": "topping", "required": True, "choices": ["Fresh Berries", "Whipped Cream"]}]}
        menu = Menu({"id": "breakfast", "items": [toast]})
        line = self.parse("two toasts with berries", menu=menu)["lines"][0]
        self.assertEqual((line["menu_item_id"], line["quantity"], line["options"]["topping"]), ("toast", 2, "Fresh Berries"))
        tagger = SimpleNamespace(tag=lambda words: ["O"] * len(words))
        session = OrderSession(menu)
        session.process("two toasts with berries.", tagger)
        changed = session.process("whipped cream.", tagger)
        self.assertEqual([(line["menu_item_id"], line["quantity"], line["options"]["topping"])
                          for line in changed["lines"]], [("toast", 2, "Whipped Cream")])
        for other in ("Avocado Toast", "Toast"):
            menu = Menu({"id": "breakfast", "items": [toast, other]})
            self.assertFalse(any(line["menu_item_id"] == "toast" for line in self.parse("toast with berries", menu=menu)["lines"]))
        toast["option_groups"][0]["choices"].append("Frozen Berries")
        menu = Menu({"id": "breakfast", "items": [toast]})
        self.assertTrue(self.parse("French toast with berries", menu=menu)["needs_clarification"])

        menu = Menu({"id": "lunch", "items": ["Classic Burger (Small)", "Classic Burger (Large)", "Taco"]})
        session = OrderSession(menu)
        order = "two classic burgers and a taco"
        session.process(order, tagger)
        for result in (session.process("large for the burger", tagger), self.parse(order + ". Size large of the burger.", menu=menu)):
            self.assertEqual([(line["menu_item_id"], line["quantity"]) for line in result["lines"]],
                             [("Classic Burger (Large)", 2), ("Taco", 1)])
            self.assertFalse(result["needs_clarification"], result["issues"])
        session = OrderSession(menu)
        session.process("one classic burger and another classic burger", tagger)
        ambiguous = session.process("small for the burger", tagger)
        self.assertEqual([line["size"] for line in ambiguous["lines"]], ["not mentioned"] * 2)
        self.assertEqual(ambiguous["status"], "needs_context")
