"""Check the shared washer manifest and define the image controls."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/run.json").read_bytes())
ACTIONS = {"intact": "pass", "chipped": "hold", "scratched": "hold"}
MODES = ("paired", "missing", "swapped")


def rows(data, split):
    raw = (data / "cases.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG["manifest"]:
        raise ValueError("wrong washer manifest")
    result = [r for r in json.loads(raw) if r["split"] == split]
    if not result:
        raise ValueError("empty split")
    for row in result:
        path = data / (row["id"] + ".png")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("wrong image")
    return result


def pair(cases, mode):
    if mode == "paired":
        return cases
    if mode == "missing":
        return [None] * len(cases)
    if mode != "swapped":
        raise ValueError(mode)
    offset = len(cases) // 3
    other = cases[offset:] + cases[:offset]
    if any(a["label"] == b["label"] or a["view"] != b["view"] for a, b in zip(cases, other)):
        raise ValueError("invalid control")
    return other


def target(label):
    return dict(condition=label, action=ACTIONS[label])
