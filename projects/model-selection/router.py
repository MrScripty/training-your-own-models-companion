"""A local suggestion only. No request is sent to another person."""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def predict(text, spec):
    counts = Counter(re.findall(r"(?u)\b\w\w+\b", text.lower()))
    features = [(i, counts[w] * idf) for i, (w, idf) in enumerate(spec["terms"]) if w in counts]
    norm = math.sqrt(sum(v*v for _, v in features))
    logits = [bias + sum(weights[i]*v / norm for i, v in features)
              for bias, weights in zip(spec["bias"], spec["weights"], strict=True)]
    values = [math.exp(x - max(logits)) for x in logits]
    probs = [x / sum(values) for x in values]
    best = max(probs)
    desk = spec["labels"][probs.index(best)] if features and best >= spec["threshold"] else "review"
    return dict(desk=desk, probabilities=probs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("message")
    args = cli.parse_args()
    with ZipFile(Path(sys.argv[0])) as archive:
        model = json.loads(archive.read("model.json"))
    print(json.dumps(dict(labels=model["labels"], **predict(args.message, model))))
