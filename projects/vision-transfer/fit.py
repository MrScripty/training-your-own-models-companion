"""Train one fixed-budget washer classifier. Add --study for the full grid of a family."""
import argparse
import json
import hashlib
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from features import Classifier, read_views
from prepare import LABELS, STUDY, seed


def subset(rows, budget, trial):
    chosen = set()
    for label in LABELS:
        objects = {r["part"] for r in rows if r["label"] == label}
        chosen.update(sorted(objects, key=lambda x: seed(f"{trial}/{x}"))[:budget])
    return [i for i, r in enumerate(rows) if r["part"] in chosen]


def batches(indices, trial, steps):
    g = torch.Generator().manual_seed(trial)
    ids = torch.tensor(indices)
    if len(ids) % STUDY["batch"]:
        raise ValueError("the comparison requires complete batches")
    sent = 0
    while sent < steps:
        for part in ids[torch.randperm(len(ids), generator=g)].split(STUDY["batch"]):
            yield part
            sent += 1
            if sent == steps:
                return


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).softmax(-1).cpu() for batch in x.split(8)]).tolist()


def fit(model, x, y, indices, trial, tune, steps):
    groups = [{"params": model.head.parameters(), "lr": STUDY["head_lr"]}]
    if tune:
        groups.append({"params": model.backbone.parameters(), "lr": STUDY["backbone_lr"]})
    optimizer = torch.optim.AdamW(groups)
    model.train()
    if not tune:
        model.backbone.eval()
    losses = []
    for index in batches(indices, trial, steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x[index])
        loss = nn.functional.cross_entropy(logits, y[index])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach().item())
    return losses


def run(args):
    args.out.mkdir(parents=True)
    rows, x, y, digest = read_views(args.data, "train", args.family)
    split = "validation"
    cases, images, _, _ = read_views(args.data, split, args.family)
    x, y, images = (v.to(args.device) for v in (x, y, images))
    gpu = args.device == "cuda"
    output = dict(family=args.family, split=split, manifest=digest, config=STUDY,
                  device=torch.cuda.get_device_name() if gpu else platform.machine(),
                  python=platform.python_version(), packages={p: version(p) for p in
                  ("torch", "torchvision", "numpy", "pillow", "transformers")}, runs=[])
    for trial in STUDY["seeds"] if args.study else [3]:
        for budget in STUDY["budgets"] if args.study else [4]:
            indices = subset(rows, budget, trial)
            for tune in (False, True) if args.study else (False,):
                torch.manual_seed(trial)
                model = Classifier(args.family, tune).to(args.device)
                if gpu:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                curve = fit(model, x, y, indices, trial, tune, STUDY["steps"] if args.study else 2)
                if gpu:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                peak = torch.cuda.max_memory_allocated() / 2**20 if gpu else None
                predictions = predict(model, images)
                record = dict(seed=trial, objects_per_class=budget, tune=tune, steps=len(curve),
                              train_ids=[rows[i]["id"] for i in indices], loss=curve, seconds=elapsed,
                              peak_mib=peak, predictions={r["id"]: p for r, p in zip(cases, predictions, strict=True)})
                if args.study:
                    path = args.out / f"{trial}-{budget}-{int(tune)}.pt"
                    torch.save((model if tune else model.head).state_dict(), path)
                    with path.open("rb") as stream:
                        record["weights"] = hashlib.file_digest(stream, "sha256").hexdigest()
                output["runs"].append(record)
                print(args.family, split, trial, budget, tune, round(elapsed, 2), "seconds", flush=True)
                del model
    (args.out / "receipt.json").write_text(json.dumps(output, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("family", choices=STUDY["models"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args()
    run(args)
