"""Recompute paired distillation scores from predictions and charge teacher time."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def score(panel, split):
    keys = {f"{split}-{i:03}" for i in range(384)}
    gold = panel["gold"]
    if panel["split"] != split or keys != gold.keys():
        raise ValueError("wrong split")
    methods = ("teacher", "direct", "hard", "soft")
    scores = {m: [] for m in methods}
    costs = {m: [] for m in methods}
    rows = panel["records"]
    if len(rows) != 12:
        raise ValueError("incomplete study")
    for i, seed in enumerate((7, 19, 31)):
        charge = 0
        for j, method in enumerate(methods):
            r = rows[4*i+j]
            pred = r["predictions"]
            if ((r["seed"], r["method"]) != (seed, method) or pred.keys() != keys
                    or r["steps"] != (300 if method == "teacher" else 200)
                    or any(p not in (0, 1, 2) for p in pred.values())):
                raise ValueError("unmatched study")
            scores[method].append(sum(pred[k] == gold[k] for k in keys) / len(keys))
            if method == "teacher":
                charge = r["seconds"] + r["label_seconds"]
            cost = r["seconds"] + (charge if method in ("hard", "soft") else 0)
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("invalid cost")
            costs[method].append(cost)
    return {m: dict(seeds=scores[m], accuracy=mean(scores[m]), cost_s=mean(costs[m])) for m in methods}


def decision(root, final):
    previous = json.loads((root / "validation/receipt.json").read_bytes())
    val = score(previous, "validation")
    chosen = max(("hard", "soft"), key=lambda m: val[m]["accuracy"])
    result = dict(validation=val, chosen=chosen)
    passes = val[chosen]["accuracy"] - val["direct"]["accuracy"] >= .02
    if final:
        panel = json.loads((root / "test/receipt.json").read_bytes())
        test = score(panel, "test")
        for old, new in zip(previous["records"], panel["records"], strict=True):
            if any(old[k] != new[k] for k in old if k != "predictions"):
                raise ValueError("weight or cost mismatch")
        result["test"] = test
        passes &= test[chosen]["accuracy"] - test["direct"]["accuracy"] >= .02
    result["passes"] = passes
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--final-test", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = decision(args.root, args.final_test)
    print(json.dumps(result, indent=2))
    if args.out:
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
