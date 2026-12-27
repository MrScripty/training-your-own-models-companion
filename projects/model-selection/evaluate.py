"""Recompute paired scores, select on validation and audit the frozen decision on test."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from fit import STUDY, identity, records
from prepare import LABELS, validate


def score(rows, cases):
    expected = {r["id"]: r["label"] for r in rows}
    probs = {c["id"]: c["probabilities"] for c in cases}
    if len(probs) != len(cases) or len(expected) != len(rows) or expected.keys() != probs.keys():
        raise ValueError("missing, extra or duplicate case IDs")
    predictions, confidence, brier, misses = {}, [], [], []
    for key, truth in expected.items():
        p = probs[key]
        if (len(p) != len(LABELS) or any(not 0 <= v <= 1 for v in p)
                or not math.isclose(sum(p), 1, abs_tol=1e-5)):
            raise ValueError("invalid class probabilities")
        predictions[key] = LABELS[p.index(max(p))]
        confidence.append(max(p))
        brier.append(sum((v - int(label == truth)) ** 2 for label, v in zip(LABELS, p)))
        if predictions[key] != truth:
            misses.append(key)
    f1, recall = [], {}
    for label in LABELS:
        tp = sum(expected[k] == predictions[k] == label for k in expected)
        support = list(expected.values()).count(label)
        recall[label] = tp / support
        f1.append(2 * tp / (support + list(predictions.values()).count(label)))
    accuracy = 1 - len(misses) / len(rows)
    return dict(macro_f1=mean(f1), recall=recall, accuracy=accuracy, brier=mean(brier),
                confidence_gap=abs(accuracy - mean(confidence)), errors=misses,
                median_ms=median(c["ms"] for c in cases))


def qualifies(metrics, method):
    candidate = metrics[method]
    gain = candidate["macro_f1"] - metrics["tfidf"]["macro_f1"]
    return gain >= STUDY["min_gain"] and min(candidate["recall"].values()) >= STUDY["minimum_recall"]


def select(metrics):
    choices = [name for name in STUDY["features"] if qualifies(metrics, name)]
    return max(choices, key=lambda name: metrics[name]["macro_f1"], default="tfidf")


def evaluate(split, folder, decision=None):
    name = "test" if decision else "validation"
    fingerprint = identity(split)
    groups = {n: records(split, n) if n in ("train", name) or decision else []
              for n in ("train", "validation", "test")}
    validate(groups)
    metrics = {}
    for method in STUDY["methods"]:
        raw = json.loads((folder / f"{method}.json").read_bytes())
        if (raw["identity"] != fingerprint or raw["split"] != name or raw["method"] != method
                or tuple(raw["labels"]) != LABELS):
            raise ValueError(f"incompatible output for {method}")
        metrics[method] = score(groups[name], raw["cases"]) | {"peak_mib": raw["peak_mib"]}
    result = dict(identity=fingerprint, split=name, metrics=metrics)
    if decision:
        prior = json.loads(decision.read_bytes())
        if prior != evaluate(split, decision.parent):
            raise ValueError("validation decision does not match saved predictions")
        chosen = prior["selected"]
        result["selected"] = chosen
        result["confirmed"] = qualifies(metrics, chosen) if chosen != "tfidf" else None
    else:
        result["selected"] = select(metrics)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--final", type=Path)
    args = parser.parse_args()
    report = evaluate(args.split, args.folder, args.final)
    with (args.folder / "report.json").open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    for method, row in report["metrics"].items():
        print(f"{method:12s} F1 {row['macro_f1']:.3f}  median {row['median_ms']:.2f} ms")
    print("Selected on validation:", report["selected"])
