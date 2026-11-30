"""Generate labeled order examples."""

import random

from .text import tokenize

GENERATOR_VERSION = 1
CATALOG = {
    "burger": [
        ("burger", "burgers"), ("cheeseburger", "cheeseburgers"),
        ("veggie burger", "veggie burgers"), ("chicken burger", "chicken burgers"),
        ("double cheeseburger", "double cheeseburgers"),
    ],
    "sandwich": [
        ("turkey sandwich", "turkey sandwiches"), ("grilled chicken sandwich", "grilled chicken sandwiches"),
        ("ham and cheese sandwich", "ham and cheese sandwiches"), ("veggie sub", "veggie subs"),
        ("tuna sandwich", "tuna sandwiches"),
    ],


    "pizza": [("pizza", "pizzas")],
    "side": [("fries", "fries"), ("sweet potato fries", "sweet potato fries"), ("onion rings", "onion rings"), ("chicken nuggets", "chicken nuggets")],
    "drink": [("coke", "cokes"), ("lemonade", "lemonades"), ("iced tea", "iced teas"), ("milkshake", "milkshakes"), ("water", "waters")],
    "coffee": [("latte", "lattes"), ("coffee", "coffees"), ("cappuccino", "cappuccinos"), ("mocha", "mochas")],
    "salad": [("caesar salad", "caesar salads"), ("garden salad", "garden salads"), ("chicken salad", "chicken salads")],
}
OPTIONS = {
    "burger": ("cheese", "bacon", "pickles", "onions", "lettuce", "ketchup", "mayo"),
    "sandwich": ("cheese", "tomatoes", "pickles", "onions", "lettuce", "mustard", "mayo"),
    "pizza": ("pepperoni", "mushrooms", "onions", "black olives", "cheese", "sausage"),
    "side": ("salt", "cheese", "ketchup", "ranch"),
    "drink": ("ice", "sugar", "lemon"),
    "coffee": ("milk", "sugar", "cream", "vanilla syrup", "whipped cream"),
    "salad": ("croutons", "tomatoes", "cheese", "ranch", "onions"),
}
COUNTS = ("one", "two", "three", "four", "1", "2", "3")


def example(parts, domain, identity):
    """Label generated text segments."""
    text = "".join(value for _, value in parts)
    tokens, tags = [], []


    for field, value in parts:
        words = tokenize(value)
        tokens.extend(words)
        tags.extend(([f"B-{field}"] + [f"I-{field}"] * (len(words) - 1)) if field and words else ["O"] * len(words))
    if tokens != tokenize(text):
        raise ValueError("Synthetic segment boundary splits a token")
    return {"id": identity, "source": f"generated/{domain}/train", "text": text,
            "tokens": tokens, "tags": tags, "weak_item_heads": 0, "synthetic": True}


def generate(per_domain=400, seed=73):
    """Generate reproducible order examples."""
    rng = random.Random(seed)

    def line(domain, pattern):
        count = rng.choice(COUNTS)
        item = rng.choice(CATALOG[domain])[0 if count in {"one", "1"} else 1]
        add, remove = rng.sample(OPTIONS[domain], 2)
        size = rng.choice(("small", "medium", "large"))
        head = [("NUMBER", count), (None, " "), ("SIZE", size), (None, " "), ("ITEM", item)]
        if pattern == 0:
            return head
        if pattern == 1:
            return head + [(None, " with "), ("TOPPING", add)]
        if pattern == 2:
            return head + [(None, " without "), ("NOT_TOPPING", remove)]
        if pattern == 3:
            return head + [(None, " with "), ("MODIFIER", "extra"), (None, " "), ("TOPPING", add), (None, " and no "), ("NOT_TOPPING", remove)]
        if pattern == 4:
            return head + [(None, ", no "), ("NOT_TOPPING", remove), (None, ", add "), ("TOPPING", add)]
        if pattern == 5:
            return [("NUMBER", count), (None, " "), ("ITEM", item), (None, ", make it "), ("SIZE", size), (None, ", with "), ("TOPPING", add)]
        if pattern == 6:
            return [("NUMBER", count), (None, " "), ("SIZE", size), (None, " "), ("ITEM", item), (None, " with no "), ("NOT_TOPPING", remove), (None, " or "), ("NOT_TOPPING", add)]
        if pattern == 7:
            return [("NUMBER", count), (None, " "), ("ITEM", item), (None, " with "), ("MODIFIER", "a little"), (None, " "), ("TOPPING", add)]
        return head + [(None, " with no "), ("NOT_MODIFIER", "extra"), (None, " "), ("TOPPING", add)]

    rows = []
    prefixes = ("", "can I get ", "I'd like ", "please add ", "could I have ", "for my order, ")
    endings = ("", ".", ", please", " please.", "?")
    for domain in CATALOG:
        for index in range(per_domain):
            parts = [(None, rng.choice(prefixes)), *line(domain, index % 9), (None, rng.choice(endings))]
            rows.append(example(parts, domain, f"generated/v{GENERATOR_VERSION}/{domain}/{index}"))
    domains = list(CATALOG)
    for index in range(per_domain):
        first, second = rng.sample(domains, 2)
        parts = [(None, rng.choice(prefixes)), *line(first, index % 9), (None, " and "), *line(second, (index + 3) % 9), (None, rng.choice(endings))]
        rows.append(example(parts, "mixed", f"generated/v{GENERATOR_VERSION}/mixed/{index}"))
    for index, text in enumerate(("hello", "thank you", "that's all", "thanks", "good morning", "no thanks")):
        rows.append(example([(None, text)], "non_order", f"generated/v{GENERATOR_VERSION}/non_order/{index}"))
    return rows
