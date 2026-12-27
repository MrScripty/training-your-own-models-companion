"""Use the original renderer with new part identities, lighting and camera noise."""

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "projects" / "vision-transfer"
spec = importlib.util.spec_from_file_location("washer_source", ROOT / "prepare.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)


def cases(study, split, count):
    for label in source.LABELS:
        for i in range(count):
            part = hashlib.sha256(
                f"workshop/{study}/{split}/{label}/{i}".encode()
            ).hexdigest()[:16]
            for view in range(2):
                yield dict(id=f"{part}-{view}", part=part, view=view, label=label)


def image(row):
    return source.render(row["part"], row["view"], row["label"])
