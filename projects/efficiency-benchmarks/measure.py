"""Apply two illustrative memory and latency limits to the audited Qwen fits."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "language-adaptation"


def profiles(records):
    totals = set()
    result = {}
    for name, prefix in [("full", "full"), ("lora", "qwen"), ("qlora", "qlora")]:
        pair = [records[f"{prefix}-{s}"] for s in (7, 19)]
        totals.update((p["tokens"], p["graded"]) for p in pair)
        mem = max(p["train_mib"] for p in pair)
        latency = max(p["median_ms"] for p in pair)
        passed = all(p["passed"] for p in pair)
        result[name] = dict(train_mib=mem, median_ms=latency, tokens=pair[0]["tokens"],
            graded=pair[0]["graded"], seconds=[p["seconds"] for p in pair],
            inference_mib=max(p["inference_mib"] for p in pair), quality=passed,
            interactive=passed and mem < 5000 and latency < 900,
            constrained=passed and mem < 4000 and latency < 1100)
    if len(totals) != 1:
        raise ValueError("different token budgets")
    return result


def replay(root):
    code = ("from study import summarize, Path, json, sys; "
            "print(json.dumps(summarize(Path(sys.argv[1]), 'test')))")
    data = subprocess.check_output([sys.executable, "-c", code, str(root.resolve())], cwd=SOURCE)
    return profiles(json.loads(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=SOURCE / "receipts/work-orders")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = replay(args.root)
    print(json.dumps(result, indent=2))
    if args.out:
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
