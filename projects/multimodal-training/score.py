"""Recompute report accuracy and defect claims independently of the model."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare import ACTIONS, CONFIG, MODES, pair, target


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate field")
    return dict(items)


def parse(text):
    try:
        value = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def score(cases, mode, outputs):
    if len(cases) != len(outputs) or {c["id"] for c in cases} != outputs.keys():
        raise ValueError("unpaired cases")
    counts = dict(total=len(cases), valid=0, exact=0, condition_errors=0,
                  false_alarms=0, wrong_defect=0, follows_image=0)
    for case, image in zip(cases, pair(cases, mode), strict=True):
        row = outputs[case["id"]]
        if row["image"] != (image and image["id"]):
            raise ValueError("wrong control")
        obj = parse(row["text"])
        label = case["label"]
        pred = obj.get("condition")
        damage = pred in ("chipped", "scratched")
        counts["valid"] += (set(obj) == {"condition", "action"} and pred in tuple(ACTIONS)
                            and obj.get("action") in ("pass", "hold"))
        counts["exact"] += obj == target(label)
        counts["condition_errors"] += pred != label
        counts["false_alarms"] += damage and label == "intact"
        counts["wrong_defect"] += damage and label != "intact" and pred != label
        counts["follows_image"] += image is not None and obj == target(image["label"])
    return counts


def audit(root, split):
    raw = (root / "cases.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG["manifest"]:
        raise ValueError("manifest mismatch")
    cases = [r for r in json.loads(raw) if r["split"] == split]
    results = {}
    for seed in ["base", *CONFIG["seeds"]]:
        report = json.loads((root / f"{seed}-{split}/receipt.json").read_bytes())
        train = report["training"]
        if (report["split"] != split or report["config"] != CONFIG
                or set(report["outputs"]) != set(MODES)):
            raise ValueError("different study")
        if seed == "base":
            if train is not None:
                raise ValueError("expected untouched weights")
        elif train["config"] != CONFIG or train["seed"] != seed or len(train["loss"]) != CONFIG["steps"]:
            raise ValueError("wrong fit")
        if split == "test":
            prior = json.loads((root / f"{seed}-validation/receipt.json").read_bytes())
            if prior["training"] != train:
                raise ValueError("checkpoint changed")
        result = {m: score(cases, m, report["outputs"][m]) for m in MODES}
        paired = result["paired"]
        best_control = max(result[m]["exact"] for m in ("missing", "swapped"))
        result["passes"] = (paired["exact"] >= .9 * len(cases) and not paired["false_alarms"]
                            and paired["exact"] - best_control >= .3 * len(cases))
        results[str(seed)] = result
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--final-test", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    records = audit(args.root, "test" if args.final_test else "validation")
    for name, row in records.items():
        print(name, row["paired"], *(row[m]["exact"] for m in MODES[1:]), row["passes"])
    if args.out:
        with args.out.open("x") as stream:
            json.dump(records, stream, indent=2)
            stream.write("\n")
