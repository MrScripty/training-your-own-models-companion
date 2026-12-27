"""Check all ranks, report the weakest query type and exercise the code guard."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from index import MODELS, ROOT, corpus, guard


def score(method, rows, questions):
    ids = {r["id"] for r in rows}
    expected = [(article, kind) for article, kind, _ in questions]
    queries = method["queries"]
    if [(q["article"], q["kind"]) for q in queries] != expected:
        raise ValueError("missing, reordered or mismatched queries")
    ranks = {}
    for q in queries:
        if len(q["order"]) != len(ids) or set(q["order"]) != ids:
            raise ValueError("each article must occur exactly once")
        if not math.isfinite(q["ms"]) or q["ms"] < 0:
            raise ValueError("invalid duration")
        ranks.setdefault(q["kind"], {})[q["article"]] = q["order"].index(q["article"]) + 1
    hits = {kind: sum(r <= 5 for r in results.values()) for kind, results in ranks.items()}
    return dict(hits=hits, first={k: list(v.values()).count(1) for k, v in ranks.items()},
                passes=min(hits.values()) >= .9 * len(ids), index_bytes=method["index_bytes"],
                median_ms=median(q["ms"] for q in queries), ranks=ranks)


def audit(root):
    rows, _, questions = corpus()
    digest = hashlib.sha256((ROOT / "data/articles.tsv").read_bytes()).hexdigest()
    results = {}
    for name in ("lexical", *MODELS):
        report = json.loads((root / name / "receipt.json").read_bytes())
        expected = {name} if name == "lexical" else {name, name + "-hybrid"}
        if report["models"] != MODELS or report["data_sha256"] != digest or report["methods"].keys() != expected:
            raise ValueError("incompatible receipt")
        for key, method in report["methods"].items():
            results[key] = score(method, rows, questions)
    checks = [(f"Z-{900+i}", "clarify") for i in range(6)]
    checks += [(a["code"] + " or " + b["code"], "clarify") for a, b in zip(rows[:6], rows[6:12])]
    checks += [(text, article if kind == "code" else "search") for article, kind, text in questions]
    observed = {text: guard(rows, text) for text, _ in checks}
    if observed != dict(checks) or len(observed) != 84:
        raise ValueError("unexpected code routing")
    return dict(methods=results, guard=observed, sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    for key, m in report["methods"].items():
        print(key, m["hits"], m["first"], m["passes"], m["index_bytes"], round(m["median_ms"], 3))
    if args.out:
        with args.out.open("x") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
