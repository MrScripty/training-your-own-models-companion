"""Produce rankings for one system. Fusion runs both searches on the same CPU."""
import argparse
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from index import MODELS, ROOT, corpus, dense, lexical


def fuse(*scores):
    ranks = [np.argsort(np.argsort(-s, kind="stable")) + 1 for s in scores]
    return sum(np.where(s > 0, 1 / (60 + r), 0) for s, r in zip(scores, ranks))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=["lexical", *MODELS])
    cli.add_argument("out", type=Path)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True)
    rows, docs, questions = corpus()
    words, sparse_size = lexical(docs)
    methods = {"lexical": (words, sparse_size)}
    if args.name != "lexical":
        search, size = dense(args.name, docs, args.offline)
        methods = {args.name: (search, size), args.name + "-hybrid": (
            lambda text: fuse(words(text), search(text)), size + sparse_size)}
    metrics = {}
    for name, (lookup, size) in methods.items():
        lookup("printer")
        results = []
        for gold, kind, query in questions:
            times = []
            for _ in range(3):
                begin = time.perf_counter()
                scores = lookup(query)
                if not np.isfinite(scores).all():
                    raise ValueError("nonfinite score")
                ordered = [rows[i]["id"] for i in np.argsort(-scores, kind="stable")]
                times.append((time.perf_counter() - begin) * 1000)
            results.append(dict(article=gold, kind=kind, order=ordered, ms=median(times)))
        metrics[name] = dict(index_bytes=size, queries=results)
        print(name, size, flush=True)
    packages = ["scikit-learn", "numpy", "scipy"] + (["torch", "transformers"] if args.name in MODELS else [])
    receipt = dict(models=MODELS, python=platform.python_version(), machine=platform.machine(),
                   packages={p: version(p) for p in packages}, methods=metrics,
                   data_sha256=hashlib.sha256((ROOT / "data/articles.tsv").read_bytes()).hexdigest())
    (args.out / "receipt.json").write_text(json.dumps(receipt) + "\n")


if __name__ == "__main__":
    main()
