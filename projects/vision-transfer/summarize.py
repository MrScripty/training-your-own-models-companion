"""Recompute the paired washer comparisons from archived per-view probabilities."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from prepare import LABELS, STUDY, inventory, seed


def score(rows, predictions):
    actual = {r["id"]: r["label"] for r in rows}
    if len(actual) != len(rows) or actual.keys() != predictions.keys():
        raise ValueError("unexpected case IDs")
    guesses, pairs = {}, defaultdict(list)
    for row in rows:
        key = row["id"]
        p = predictions[key]
        if len(p) != 3 or not math.isclose(sum(p), 1, abs_tol=1e-5) or any(not 0 <= v <= 1 for v in p):
            raise ValueError("invalid scores")
        guesses[key] = LABELS[p.index(max(p))]
        pairs[row["part"]].append(guesses[key] == actual[key])
    if any(len(group) != STUDY["views"] for group in pairs.values()):
        raise ValueError("incomplete object")
    tp = Counter(actual[k] for k in actual if actual[k] == guesses[k])
    den = Counter(actual.values()) + Counter(guesses.values())
    return dict(f1=mean(2 * tp[k] / den[k] for k in LABELS),
                misses=sum(actual[k] != "intact" and guesses[k] == "intact" for k in actual),
                pairs=sum(all(group) for group in pairs.values()))


def summarize(paths, split):
    records, manifest = {}, set()
    rows = [r for r in inventory() if r["split"] == split]
    training = [r for r in inventory() if r["split"] == "train"]
    for family in STUDY["models"]:
        report = json.loads((paths / f"{family}-{split}" / "receipt.json").read_bytes())
        if report["family"] != family or report["config"] != STUDY or report["split"] != split:
            raise ValueError("mismatched study")
        manifest.add(report["manifest"])
        for run in report["runs"]:
            n, s, tune = run["objects_per_class"], run["seed"], run["tune"]
            key = family, n, s, tune
            if run["steps"] != STUDY["steps"] or key in records:
                raise ValueError("duplicate or unmatched fit")
            chosen = set()
            for label in LABELS:
                objects = {r["part"] for r in training if r["label"] == label}
                chosen.update(sorted(objects, key=lambda p: seed(f"{s}/{p}"))[:n])
            if run["train_ids"] != [r["id"] for r in training if r["part"] in chosen]:
                raise ValueError("unpaired training set")
            records[key] = score(rows, run["predictions"])
    if len(records) != 24 or len(manifest) != 1:
        raise ValueError("expected 24 fits on one dataset")
    summary = {}
    for family in STUDY["models"]:
        for n in STUDY["budgets"]:
            result = {}
            for tune in [False, True]:
                runs = [records[family, n, s, tune] for s in STUDY["seeds"]]
                result["tuned" if tune else "frozen"] = {k: mean(r[k] for r in runs) for k in runs[0]}
            a, b = result["frozen"], result["tuned"]
            result["clears"] = b["f1"] - a["f1"] >= .05 and b["misses"] <= a["misses"]
            summary[f"{family}_{n}"] = result
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("--final-test", action="store_true")
    args = cli.parse_args()
    results = summarize(args.results, "test" if args.final_test else "validation")
    for key, pair in results.items():
        print(key, *(f"{pair[mode]['f1']:.3f} ({pair[mode]['misses']:g} misses)" for mode in ("frozen", "tuned")),
              pair["clears"])
