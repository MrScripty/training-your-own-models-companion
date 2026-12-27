"""Build a deterministic Python zip application and compare its scores with the fit."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from fit import LABELS, ROOT, STUDY, records
from prepare import prepare
from router import predict

LIMIT = 100 * 1024


def fit(split):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    rows = records(split, "train")
    vectorizer = TfidfVectorizer()
    x = vectorizer.fit_transform([r["text"] for r in rows])
    clf = LogisticRegression(alpha=STUDY["alpha"], max_iter=1000, tol=1e-7).fit(x, [r["label"] for r in rows])
    if tuple(clf.classes_) != LABELS or max(clf.n_iter_) >= 1000:
        raise ValueError("unexpected fit")
    return dict(labels=LABELS, threshold=.6, bias=clf.intercept_.tolist(), weights=clf.coef_.tolist(),
                terms=list(zip(vectorizer.get_feature_names_out().tolist(), vectorizer.idf_.tolist(), strict=True)))


def summarize(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate case")
    answers = [r for r in rows if r["desk"] != "review"]
    return dict(total=len(rows), suggested=len(answers), correct=sum(r["desk"] == r["label"] for r in answers),
                unsafe=sum(r["label"] == "review" for r in answers))


def build(out):
    out.mkdir(parents=True)
    split = out / "split"
    prepare(split)
    spec = fit(split)
    path = out / "router.pyz"
    with ZipFile(path, "x") as archive:
        archive.writestr(ZipInfo("__main__.py"), (ROOT/"router.py").read_bytes(), compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo("model.json"), json.dumps(spec, allow_nan=False), compress_type=ZIP_DEFLATED)
    if path.stat().st_size > LIMIT:
        raise ValueError("package too large")
    reference = json.loads((ROOT/"receipts/routing/validation/tfidf.json").read_bytes())
    rows = []
    for case, saved in zip(records(split, "validation"), reference["cases"], strict=True):
        result = predict(case["text"], spec)
        if case["id"] != saved["id"] or not all(math.isclose(a, b, rel_tol=0., abs_tol=1e-8)
                for a, b in zip(result["probabilities"], saved["probabilities"], strict=True)):
            raise ValueError("validation prediction changed")
        rows.append(dict(**case, **result))
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                threshold=spec["threshold"], cases=rows, validation=summarize(rows))


def check(out):
    path = out / "router.pyz"
    saved = json.loads((out/"package.json").read_bytes())
    if saved["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("application changed")
    raw = (ROOT / "data/new-desk.tsv").read_bytes()
    cases = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))
    with ZipFile(path) as archive:
        spec = json.loads(archive.read("model.json"))
    rows = []
    for case in cases:
        actual = json.loads(subprocess.check_output([sys.executable, "-I", str(path), "--", case["text"]]))
        if actual != dict(labels=list(LABELS), **predict(case["text"], spec)):
            raise ValueError("packaged output changed")
        rows.append(dict(**case, **actual))
    summary = summarize(rows)
    return dict(sha256=saved["sha256"], cases=rows, data_sha256=hashlib.sha256(raw).hexdigest(),
                holdout=summary, passes=eligible(summary))


def eligible(summary):
    return (summary["suggested"]*3 >= summary["total"] and summary["suggested"] > 0
            and summary["correct"] >= .8*summary["suggested"] and not summary["unsafe"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--new-desk", action="store_true")
    args = cli.parse_args()
    result = check(args.out) if args.new_desk else build(args.out)
    with (args.out / ("new-desk.json" if args.new_desk else "package.json")).open("x") as stream:
        json.dump(result, stream, indent=1)
        stream.write("\n")
    print({k: v for k, v in result.items() if k != "cases"})
