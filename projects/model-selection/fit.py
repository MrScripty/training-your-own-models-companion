"""Run one fixed CPU recipe per process. Use evaluate.py to compare the result files."""
import argparse
import importlib.metadata
import json
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

from prepare import LABELS, ROOT, digest

STUDY = json.loads((ROOT / "configs/study.json").read_bytes())


def identity(split):
    paths = ["fit.py", "evaluate.py", "prepare.py", "configs/study.json", "configs/split.json",
             "data/requests.tsv", "protocol.md"]
    return {"manifest": digest((split / "manifest.json").read_bytes()),
            "files": {p: digest((ROOT / p).read_bytes()) for p in paths}}


def records(split, name):
    manifest = json.loads((split / "manifest.json").read_bytes())
    raw = (split / f"{name}.jsonl").read_bytes()
    if (digest(raw) != manifest["splits"][name]["sha256"]
            or manifest["source_sha256"] != digest((ROOT / "data/requests.tsv").read_bytes())
            or manifest["config"] != json.loads((ROOT / "configs/split.json").read_bytes())):
        raise ValueError("split or source has changed")
    return [json.loads(line) for line in raw.splitlines()]


def frozen(method, offline):
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id, revision, pooling = STUDY["features"][method]
    torch.manual_seed(0)
    options = dict(revision=revision, local_files_only=offline, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(model_id, **options, dtype=torch.float32, use_safetensors=True).eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    @torch.inference_mode()
    def encode(texts):
        vectors = []
        batch = STUDY["batch"]
        for i in range(0, len(texts), batch):
            inputs = tokenizer(texts[i:i + batch], padding=True, return_tensors="pt")
            mask = inputs["attention_mask"]
            hidden = model(**inputs).last_hidden_state
            lengths = mask.sum(1)
            if pooling == "mean":
                pooled = (hidden * mask.unsqueeze(-1)).sum(1) / lengths[:, None]
            else:
                pooled = hidden[torch.arange(len(lengths)), lengths - 1]
            vectors.append(torch.nn.functional.normalize(pooled))
        return torch.cat(vectors).numpy()
    return encode


def train(rows, method, offline):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    if method == "majority":
        prior = np.array([labels.count(label) / len(labels) for label in LABELS])
        return lambda messages: np.tile(prior, (len(messages), 1)), 0
    if method == "tfidf":
        encode = TfidfVectorizer().fit(texts).transform
    else:
        encode = frozen(method, offline)
    head = LogisticRegression(alpha=STUDY["alpha"], max_iter=1000, tol=1e-7).fit(encode(texts), labels)
    if tuple(head.classes_) != LABELS or max(head.n_iter_) >= head.max_iter:
        raise ValueError("incomplete label inventory or unconverged classifier")
    return lambda messages: head.predict_proba(encode(messages)), int(max(head.n_iter_))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("method", choices=STUDY["methods"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--final", type=Path, help="frozen validation decision from evaluate.py")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("peak RSS reporting here requires Linux")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(STUDY["threads"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    start = perf_counter()
    fingerprint = identity(args.split)
    if args.final:
        from evaluate import evaluate
        freeze = json.loads(args.final.read_bytes())
        if freeze != evaluate(args.split, args.final.parent):
            parser.error("a matching validation decision is required")
    name = "test" if args.final else "validation"
    train_rows = records(args.split, "train")
    predict, iterations = train(train_rows, args.method, args.offline)
    elapsed = perf_counter() - start
    rows = records(args.split, name)
    predict([train_rows[0]["text"]])
    predictions = []
    for row in rows:
        before = perf_counter()
        probs = predict([row["text"]])[0]
        predictions.append(dict(id=row["id"], probabilities=probs.tolist(), ms=1000 * (perf_counter() - before)))
    packages = ["numpy", "scipy", "scikit-learn"]
    if args.method in STUDY["features"]:
        packages += ["torch", "transformers", "safetensors"]
    result = dict(split=name, identity=fingerprint, method=args.method, cases=predictions,
                  labels=LABELS, head_iterations=iterations, load_and_fit_s=elapsed,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                  packages={p: importlib.metadata.version(p) for p in packages})
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (args.method + ".json")).open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
