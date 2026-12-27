"""Small exact search indexes. Only document text reaches fit()."""
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "configs/models.json").read_bytes())


def corpus():
    with (ROOT / "data/articles.tsv").open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream, delimiter="\t"), key=lambda row: row["id"])
    if any(len({r[k] for r in rows}) != len(rows) for k in ("id", "code", "question")):
        raise ValueError("duplicate article, code or query")
    docs = [" ".join(r[k] for k in ("code", "device", "symptom", "remedy")) for r in rows]
    queries = [(r["id"], kind, text) for r in rows for kind, text in
               (("code", r["code"]), ("named", r["device"] + " " + r["question"]), ("plain", r["question"]))]
    return rows, docs, queries


def guard(rows, query):
    codes = set(re.findall(r"\b[A-Z]-\d{3}\b", query.upper()))
    known = {r["code"]: r["id"] for r in rows}
    if not codes:
        return "search"
    return known.get(next(iter(codes)), "clarify") if len(codes) == 1 else "clarify"


def lexical(docs):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+(?:-\w+)*\b")
    matrix = vectorizer.fit_transform(docs)

    def search(q):
        return (matrix @ vectorizer.transform([q]).T).toarray().ravel()

    return search, matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def dense(name, docs, offline):
    import torch
    from transformers import AutoModel, AutoTokenizer

    repo, rev = MODELS[name]
    kwargs = dict(revision=rev, local_files_only=offline, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(repo, **kwargs)
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(repo, use_safetensors=True, dtype=torch.float32, **kwargs).eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    @torch.inference_mode()
    def encode(texts):
        inputs = tok(texts, padding=True, return_tensors="pt")
        hidden = model(**inputs).last_hidden_state
        mask = inputs.attention_mask
        if name == "mini":
            vectors = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        elif name == "bge":
            vectors = hidden[:, 0]
        else:
            vectors = hidden[torch.arange(len(texts)), mask.sum(1) - 1]
        return torch.nn.functional.normalize(vectors).numpy().copy()

    prefix = {"mini": "", "bge": "Represent this sentence for searching relevant passages: ",
              "qwen": "Instruct: Given a staff question about office equipment, retrieve the help article that answers it.\nQuery: "}[name]
    matrix = np.concatenate([encode(docs[i:i + 8]) for i in range(0, len(docs), 8)])
    return lambda q: matrix @ encode([prefix + q])[0], matrix.nbytes
