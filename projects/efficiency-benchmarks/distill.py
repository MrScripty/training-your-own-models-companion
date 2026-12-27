"""Fit a small CPU teacher and three matched students on invented sensor readings."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (7, 19, 31)
METHODS = ("teacher", "direct", "hard", "soft")
SPLITS = {"train": (256, 151), "pool": (768, 152), "validation": (384, 153), "test": (384, 154)}


def data(split):
    n, seed = SPLITS[split]
    x = 2 * torch.rand((n, 6), generator=torch.Generator().manual_seed(seed)) - 1
    if split == "pool":
        return x, None
    a, b, c, d, e, f = x.T
    scores = torch.stack([a*b + .5*c, c*d - .5*e, e*f + .5*a], dim=1)
    return x, scores.argmax(1)


def network(method, seed):
    torch.manual_seed(seed)
    width = 64 if method == "teacher" else 12
    return nn.Sequential(nn.Linear(6, width), nn.ReLU(), nn.Linear(width, 3))


def objective(output, y, method, extra):
    if method in ("teacher", "direct"):
        return F.cross_entropy(output, y)
    known, other = output.chunk(2)
    if method == "soft":
        imitation = 4 * F.cross_entropy(other / 2, (extra / 2).softmax(1))
    elif method == "hard":
        imitation = F.cross_entropy(other, extra.argmax(1))
    else:
        raise ValueError(method)
    return .5 * (F.cross_entropy(known, y) + imitation)


def fit(method, seed, logits):
    x, y = data("train")
    pool, _ = data("pool")
    model = network(method, seed)
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    rng = torch.Generator().manual_seed(seed + 100)
    steps = 300 if method == "teacher" else 200
    start = perf_counter()
    for _ in range(steps):
        ids = torch.randint(len(x), (32,), generator=rng)
        more = torch.randint(len(pool), (16,), generator=rng)
        if method in ("direct", "teacher"):
            batch, target, extra = x[ids], y[ids], None
        else:
            batch = torch.cat([x[ids[:16]], pool[more]])
            target, extra = y[ids[:16]], logits[more]
        opt.zero_grad(set_to_none=True)
        loss = objective(model(batch), target, method, extra)
        loss.backward()
        opt.step()
    duration = perf_counter() - start
    return model.eval(), dict(seconds=duration, steps=steps, parameters=sum(p.numel() for p in model.parameters()))


def panel(args):
    torch.set_num_threads(1)
    split = "test" if args.validation else "validation"
    x, y = data(split)
    ids = [f"{split}-{i:03}" for i in range(len(x))]
    if args.validation:
        previous = json.loads((args.validation / "receipt.json").read_bytes())
        if previous["split"] != "validation":
            raise ValueError("expected validation weights")
    args.out.mkdir(parents=True)
    records = []
    for seed in SEEDS:
        logits = None
        for method in METHODS:
            suffix = f"{seed}-{method}.pt"
            if args.validation:
                path = args.validation / suffix
                old = previous["records"][len(records)]
                if (old["seed"], old["method"], old["digest"]) != (seed, method, hashlib.sha256(path.read_bytes()).hexdigest()):
                    raise ValueError("checkpoint mismatch")
                model = network(method, seed)
                model.load_state_dict(torch.load(path, weights_only=True))
                model.eval()
                record = {k: v for k, v in old.items() if k != "predictions"}
            else:
                model, record = fit(method, seed, logits)
                if method == "teacher":
                    pool = data("pool")[0]
                    start = perf_counter()
                    with torch.no_grad():
                        logits = model(pool)
                    record["label_seconds"] = perf_counter() - start
                path = args.out / suffix
                torch.save(model.state_dict(), path)
                record.update(seed=seed, method=method, digest=hashlib.sha256(path.read_bytes()).hexdigest())
            with torch.no_grad():
                record["predictions"] = dict(zip(ids, model(x).argmax(1).tolist(), strict=True))
            records.append(record)
    result = dict(split=split, gold=dict(zip(ids, y.tolist(), strict=True)), records=records,
                  data_seeds=SPLITS, python=platform.python_version(), torch=torch.__version__,
                  script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), threads=1)
    if args.validation and result["script"] != previous["script"]:
        raise ValueError("different script")
    (args.out / "receipt.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--validation", type=Path)
    panel(cli.parse_args())
