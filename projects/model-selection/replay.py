"""Audit the archived case files without downloading weights or training models."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from evaluate import evaluate
from fit import STUDY, records
from prepare import LABELS, ROOT, prepare

ARCHIVE = ROOT / "receipts/routing"


def replay(split, archive=ARCHIVE):
    prepare(split)
    if (split / "manifest.json").read_bytes() != (archive / "manifest.json").read_bytes():
        raise ValueError("split manifest differs from archived run")
    decision = archive / "validation/report.json"
    reports = {}
    for name in ("validation", "test"):
        folder = archive / name
        report = evaluate(split, folder, decision if name == "test" else None)
        if report != json.loads((folder / "report.json").read_bytes()):
            raise ValueError(f"{name} scores differ from saved report")
        reports[name] = report
    return reports


def export(split, out):
    methods = STUDY["methods"]
    cases = {r["id"]: {"case": r["id"], "customer": r["customer"], "truth": r["label"]}
             for r in records(split, "test")}
    for method in methods:
        for row in json.loads((ARCHIVE / "test" / (method + ".json")).read_bytes())["cases"]:
            p = row["probabilities"]
            cases[row["id"]][method] = LABELS[p.index(max(p))]
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["case", "customer", "truth", *methods], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        split = Path(tmp) / "split"
        results = replay(split)
        for method in STUDY["methods"]:
            scores = [results[name]["metrics"][method]["macro_f1"] for name in ("validation", "test")]
            print(f"{method:12s} validation {scores[0]:.3f}   test {scores[1]:.3f}")
        print("Validation choice:", results["validation"]["selected"])
        print("Cleared test gates:", results["test"]["confirmed"])
        if args.export:
            export(split, args.export)
