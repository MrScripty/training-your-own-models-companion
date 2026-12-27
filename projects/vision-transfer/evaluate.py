"""Evaluate saved validation checkpoints on held-out objects. Run once after freezing settings."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from features import Classifier, read_views
from fit import predict
from prepare import STUDY


def evaluate(data, run, out, device):
    report = json.loads((run / "receipt.json").read_bytes())
    if report["config"] != STUDY or report["split"] != "validation" or len(report["runs"]) != 8:
        raise ValueError("expected a full validation study")
    family = report["family"]
    rows, x, _, digest = read_views(data, "test", family)
    if report["manifest"] != digest:
        raise ValueError("dataset changed")
    out.mkdir(parents=True)
    report["split"] = "test"
    report["inference_device"] = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    x = x.to(device)
    for row in report["runs"]:
        path = run / f"{row['seed']}-{row['objects_per_class']}-{int(row['tune'])}.pt"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["weights"]:
                raise ValueError("checkpoint changed")
            stream.seek(0)
            state = torch.load(stream, weights_only=True, map_location="cpu")
        model = Classifier(family, row["tune"])
        (model if row["tune"] else model.head).load_state_dict(state)
        del state
        predictions = predict(model.to(device), x)
        row["predictions"] = {r["id"]: p for r, p in zip(rows, predictions, strict=True)}
        del model
    (out / "receipt.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    evaluate(args.data, args.run, args.out, args.device)
