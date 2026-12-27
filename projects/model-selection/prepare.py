"""Materialize customer-disjoint message splits from the checked-in corpus."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("access", "delivery", "invoice", "refund")
SPLITS = ("train", "validation", "test")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def validate(splits):
    owners, ids, texts = {}, set(), set()
    for name in SPLITS:
        for row in splits[name]:
            if row["id"] in ids:
                raise ValueError("duplicate case ID")
            ids.add(row["id"])
            if owners.setdefault(row["customer"], name) != name:
                raise ValueError("customer crosses splits")
            key = " ".join(row["text"].casefold().split())
            if not key or key in texts:
                raise ValueError("empty or duplicated message")
            texts.add(key)


def prepare(out, source=ROOT / "data/requests.tsv", config=ROOT / "configs/split.json"):
    settings = json.loads(config.read_bytes())
    counts = settings["customers_per_label"]
    if set(counts) != set(SPLITS) or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("expected positive group counts for train, validation and test")
    groups = defaultdict(list)
    seen = set()
    with source.open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream, delimiter="\t"):
            customer = item["customer"]
            if not customer or customer in seen:
                raise ValueError("missing or duplicate customer")
            seen.add(customer)
            groups[item["label"]].append(item)
    if set(groups) != set(LABELS):
        raise ValueError("unexpected label inventory")
    splits = {name: [] for name in SPLITS}
    for label in LABELS:
        group = groups[label]
        if len(group) != sum(counts.values()):
            raise ValueError("customer count does not match config")
        group.sort(key=lambda x: digest(f"{settings['seed']}:{x['customer']}".encode()))
        offset = 0
        for name in SPLITS:
            for item in group[offset:offset + counts[name]]:
                for field in ("first", "followup"):
                    splits[name].append(dict(id=item["customer"] + "-" + field, customer=item["customer"],
                                             text=item[field], label=label))
            offset += counts[name]
    validate(splits)
    out.mkdir(parents=True)
    manifest = {"source_sha256": digest(source.read_bytes()), "config": settings, "splits": {}}
    for name, rows in splits.items():
        payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
        (out / f"{name}.jsonl").write_bytes(payload)
        manifest["splits"][name] = dict(sha256=digest(payload), customers=len({r["customer"] for r in rows}),
                                        messages=Counter(r["label"] for r in rows))
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (out / "manifest.json").write_bytes(raw)
    return digest(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(prepare(parser.parse_args().output))
