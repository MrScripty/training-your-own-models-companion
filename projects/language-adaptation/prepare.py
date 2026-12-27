"""Create fictional work orders. Every job stays in one split."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
PLANS = ("uncertain", "dated", "open", "undated")
NAMES = ("Ali", "Ruth", "Ben", "Dina", "Bea", "Sam")
DAYS = ("Monday", "Tuesday", "Friday")
ACTIONS = ("file the report", "check the lists", "call the client", "collect signatures")
BLOCKERS = ("a permit", "spare parts", "the key", "a deposit")


def make_case(job, i, rng):
    name, action, day = (rng.choice(c) for c in (NAMES, ACTIONS, DAYS))
    kind = PLANS[i % 4]
    request, plan = {
        "uncertain": (f"{name} might {action} on {day}, but has not committed.", "not agreed"),
        "open": ("We haven't decided what comes next.", "not agreed"),
        "dated": (f"On {day}, {name} agreed to {action} that same day.", f"{name} will {action} on {day}"),
        "undated": (f"{name} has agreed to {action}. No day set.", f"{name} will {action}, no date set")
    }[kind]
    status = ("partly done", "done", "blocked", "partly done", "blocked", "partly done", "done", "done")[i]
    count, wrong, failed = rng.sample(range(15, 200), 3)
    failed = failed % 7 + 2
    corrected = i in (0, 1, 5, 6)
    if status == "blocked":
        reason = rng.choice(BLOCKERS)
        body, result = f"We cannot start until we get {reason}.", f"Waiting for {reason}"
    else:
        total = f"We counted {wrong} units. Correction, {count} units." if corrected else f"We counted {count} units."
        defect = f"{failed} damaged" if status == "partly done" else "no problems"
        body, result = f"{total} Inspection found {defect}.", f"{count} units inspected, {defect}"
    fields = dict(job=job, status=status, result=result, plan=plan)
    return dict(message=f"{job}. {body} {request}", fields=fields, kind=kind, corrected=corrected,
                target=f"{job}: {status}. {result}. Next step: {plan}.")


def validate(groups):
    owners, ids, messages = {}, set(), set()
    probes = json.loads((ROOT / "data/probes.json").read_bytes())
    messages.update(r["message"] for r in probes)
    for split, rows in groups.items():
        for row in rows:
            if owners.setdefault(row["fields"]["job"], split) != split:
                raise ValueError("job crosses splits")
            if row["id"] in ids or row["message"] in messages:
                raise ValueError("duplicate ID, message or development probe")
            ids.add(row["id"])
            messages.add(row["message"])


def generate():
    cfg = json.loads((ROOT / "configs/split.json").read_bytes())
    groups = {}
    for split in SPLITS:
        rows = []
        for job in cfg[split]:
            rng = random.Random(f"{cfg['seed']}/{job}")
            for i in range(8):
                rows.append(dict(id=f"{split}-{len(rows):03}", **make_case(job, i, rng)))
        groups[split] = rows
    validate(groups)
    return groups


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def check_templates(groups, offline):
    from transformers import AutoTokenizer
    from render import render

    inventory = {}
    for family, (model, rev) in json.loads((ROOT / "configs/models.json").read_bytes()).items():
        tok = AutoTokenizer.from_pretrained(model, revision=rev, local_files_only=offline, trust_remote_code=False)
        inventory[family] = {}
        for split, rows in groups.items():
            lengths = {r["id"]: len(render(tok, r, 256)["input_ids"]) for r in rows}
            inventory[family][split] = dict(ids=fingerprint(sorted(lengths)), longest=max(lengths.values()))
    return inventory


def prepare(output, templates=False, offline=False):
    groups = generate()
    report = {}
    for split, rows in groups.items():
        report[split] = dict(cases=len(rows), jobs=len({r["fields"]["job"] for r in rows}),
                             sha256=fingerprint(rows), plans=Counter(r["kind"] for r in rows))
    if templates:
        report["templates"] = check_templates(groups, offline)
    output.mkdir(parents=True)
    for split, rows in groups.items():
        (output / f"{split}.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--templates", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.templates, args.offline), indent=2))
