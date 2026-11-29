"""Define shared extraction labels."""

SCHEMA_VERSION = 2
FIELDS = (
    "NUMBER", "ITEM", "SIZE", "TOPPING", "NOT_TOPPING", "MODIFIER", "NOT_MODIFIER",
    "STYLE", "NOT_STYLE", "CONTAINER", "VOLUME",
)
LABELS = ["O", *[f"{prefix}-{field}" for field in FIELDS for prefix in ("B", "I")]]
LABEL2ID = {label: index for index, label in enumerate(LABELS)}

ALIASES = {
    "NUMBER": "NUMBER", "SIZE": "SIZE", "ITEM": "ITEM",
    "BASE_SANDWICH": "ITEM", "MAIN_DISH_TYPE": "ITEM", "SIDE_TYPE": "ITEM",
    "DRINK_TYPE": "ITEM", "DRINKTYPE": "ITEM",
    "MAIN_FILLING": "TOPPING", "RICE_FILLING": "TOPPING", "BEAN_FILLING": "TOPPING",
    "SALSA_TOPPING": "TOPPING", "TOPPING": "TOPPING",
    "QUANTITY": "MODIFIER", "MODIFIER": "MODIFIER", "STYLE": "STYLE",
    "CONTAINERTYPE": "CONTAINER", "CONTAINER": "CONTAINER", "VOLUME": "VOLUME",
}


def field_name(label, negated=False):
    """Map source slots to shared fields."""
    if label not in ALIASES:
        raise ValueError(f"unsupported_slot:{label}")
    field = ALIASES[label]
    if negated:
        field = f"NOT_{field}"
    if field not in FIELDS:
        raise ValueError(f"unsupported_slot:{field}")
    return field


def label_map():
    """Return the shared label mapping."""
    return {
        "schema_version": SCHEMA_VERSION,
        "labels": LABELS,
        "label2id": LABEL2ID,
        "id2label": {str(index): label for index, label in enumerate(LABELS)},
    }
