"""Evaluate selective routing against single, unrelated and mixed messages."""
import csv
import json
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from audit import ROOT, digest

sys.path.insert(0,str(ROOT.parent/"projects/model-selection"))
from prepare import prepare

PACKAGES = ["scikit-learn","numpy","scipy"]


def experiment(cfg, split, folder, number):
    path = folder/"split"
    if not path.exists():
        prepare(path)
    rows = [json.loads(line) for line in (path/"train.jsonl").read_text().splitlines()]
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    if cfg.get("reject"):
        extra = (ROOT/"data/routing-reject.txt").read_text().splitlines()
        texts += extra
        labels.extend(["review"]*len(extra))
    panel = list(csv.reader((ROOT/f"data/routing-{split}.tsv").read_text().splitlines(),delimiter="\t"))
    if len(panel)!=36 or len(set(t for _,t in panel)-set(texts))!=36:
        raise ValueError("duplicate or missing message")
    keys = [f"{split}-{i+1:02}" for i in range(len(panel))]
    gold = {k:r[0] for k,r in zip(keys,panel,strict=True)}
    encoder = TfidfVectorizer()
    x = encoder.fit_transform(texts)
    model = LogisticRegression(alpha=.1,max_iter=1000,tol=1e-7).fit(x,labels)
    weights = digest([encoder.vocabulary_,encoder.idf_.tolist(),model.coef_.tolist(),
                      model.intercept_.tolist(),model.classes_.tolist()])
    answers, evidence = {}, {}
    for key,(_,text) in zip(keys,panel,strict=True):
        v = encoder.transform([text])
        p = model.predict_proba(v)[0]
        best = str(model.classes_[p.argmax()])
        decision = best if v.nnz and max(p)>=cfg["threshold"] else "review"
        answers[key] = decision
        evidence[key] = [text,best,float(max(p))]
    return gold,[dict(seed=0,answers=answers,weights=weights,evidence=evidence)],dict(
        device="cpu",train=len(labels),source=digest([texts,labels]))
