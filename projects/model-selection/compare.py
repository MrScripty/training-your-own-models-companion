"""Compare two simple routers on the same invented validation requests."""
import argparse
import json
from collections import Counter
from pathlib import Path

# Each group represents one customer. Related messages must stay together.
TRAIN = (
    ("a", "refund", "return my order"),
    ("a", "refund", "refund my order"),
    ("b", "refund", "refund a purchase"),
    ("c", "access", "reset my password"),
    ("d", "access", "unlock account"),
)
VALID = (
    ("e", "refund", "refund this purchase"),
    ("f", "access", "reset password"),
    ("g", "access", "cannot sign in"),
    ("h", "refund", "return an order"),
)


def compare(train, valid):
    if {g for g, _, _ in train} & {g for g, _, _ in valid}:
        raise ValueError("a customer crosses the split")
    if len({g for g, _, _ in valid}) != len(valid):
        raise ValueError("expected one validation message per customer")
    majority = Counter(label for _, label, _ in train).most_common(1)[0][0]
    cases = []
    for customer, truth, text in valid:
        words = set(text.split())
        nearest = max(train, key=lambda row: len(words.intersection(row[2].split())))
        cases.append(dict(customer=customer, truth=truth, majority=majority, overlap=nearest[1]))
    scores = {method: sum(row[method] == row["truth"] for row in cases) / len(cases)
              for method in ("majority", "overlap")}
    return {"split": "validation", "cases": cases, "accuracy": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = compare(TRAIN, VALID)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(report["accuracy"])
