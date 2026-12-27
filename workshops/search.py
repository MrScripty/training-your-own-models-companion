"""Which signal deserves a vote in a help ticket?"""

import csv
import sys

import numpy as np
from lookup import identify
from audit import ROOT, digest

sys.path.insert(0, str(ROOT.parent / "projects/retrieval"))
from index import corpus, dense, lexical, MODELS
from rank import fuse

PACKAGES = ["torch", "transformers", "numpy", "scikit-learn", "scipy"]


def panel(rows, split):
    with (ROOT / "data/queries.tsv").open() as stream:
        questions = list(csv.DictReader(stream, delimiter="\t"))
    for r, q in zip(rows, questions, strict=True):
        if r["id"] != q["id"] or q["test"] == q["validation"]:
            raise ValueError("unexpected query pair")
        code = r["code"]
        ticket = (
            f"Paperwork from the front office. How do I clear {code}?"
            if split == "validation"
            else f"Help needed with {code} at the shared computer."
        )
        compact = (
            f"Notes say {code.replace('-', '')} after restart."
            if split == "validation"
            else f"Which instructions cover {code.replace('-', '')} please?"
        )
        for kind, text in zip(
            ("plain", "ticket", "compact"), (q[split], ticket, compact)
        ):
            yield f"{kind}-{split}-{r['id']}", r["id"], text


def rank(cfg, query, words, vectors, rows):
    method = cfg["method"]
    if method == "words":
        return words
    if method == "mini":
        return vectors
    if method == "fusion":
        return fuse(words, vectors)
    if method == "boost":
        return vectors + cfg["weight"] * words
    if method == "switch":
        return words if words.max() >= cfg["minimum"] else vectors
    if method == "lookup":
        codes = {row["code"]: i for i, row in enumerate(rows)}
        key = identify(query, set(codes), cfg["compact"])
        if key == "clarify":
            raise ValueError("ask which article before ranking")
        if key == "search":
            return vectors + cfg.get("weight", 0) * words
        promoted = vectors.copy()
        promoted[codes[key]] = vectors.max() + 1
        return promoted
    raise ValueError(method)


def experiment(cfg, split, folder, number):
    rows, docs, _ = corpus()
    word, _ = lexical(docs)
    embed, _ = dense("mini", docs, False)
    answers, gold, questions = {}, {}, {}
    for key, label, query in panel(rows, split):
        scores = rank(cfg, query, word(query), embed(query), rows)
        top = np.argsort(-scores, kind="stable")[:3]
        answers[key] = [rows[i]["id"] for i in top]
        gold[key] = label
        questions[key] = query
    weights = digest([docs, MODELS["mini"]])
    return (
        gold,
        [dict(seed=0, answers=answers, weights=weights)],
        dict(
            device="cpu",
            checkpoint=MODELS["mini"],
            questions=questions,
            corpus=digest(docs),
        ),
    )
