"""Download pinned public datasets."""

import json
from pathlib import Path
from urllib.request import urlopen

FOOD_REVISION = "82df0797d254637a06153aae13470ac14a88bf77"
PIZZA_REVISION = "814d6d0f0e26e9ba5c45be281fd432dc4d069b05"


def download_all(output="data/raw"):
    """Download training and development data."""
    sources = (
        ("foodordering", "food-ordering-semantic-parsing-dataset", FOOD_REVISION,
         ("LICENSE", "README.md", "data/burrito/train.json", "data/burrito/dev.json",
          "data/sub/train.json", "data/sub/dev.json", "data/burger/dev.json", "data/coffee/dev.json")),
        ("pizza", "pizza-semantic-parsing-dataset", PIZZA_REVISION,
         ("LICENSE", "README.md", "data/PIZZA_train.10_percent.json.zip", "data/PIZZA_dev.json")),
    )
    for name, repository, revision, files in sources:
        for remote in files:
            target = Path(output) / name / remote.removeprefix("data/")
            if target.exists():
                print(f"Already exists: {target}", flush=True)
                continue
            url = f"https://raw.githubusercontent.com/amazon-science/{repository}/{revision}/{remote}"
            with urlopen(url, timeout=120) as response:
                content = response.read()
            if remote.endswith(".json"):
                for line in content.decode("utf-8").splitlines():
                    if line.strip():
                        json.loads(line)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
            print(f"Downloaded {target}", flush=True)
