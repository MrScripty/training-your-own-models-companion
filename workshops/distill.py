"""A controlled teacher and student comparison on an invented three-way rule."""

import hashlib
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from audit import SEEDS

PACKAGES = ["torch"]


def readings(n, seed):
    x = 2 * torch.rand((n, 6), generator=torch.Generator().manual_seed(seed)) - 1
    a, b, c, d, e, f = x.T
    return x, torch.stack(
        [a * b + 0.5 * c, c * d - 0.5 * e, e * f + 0.5 * a], dim=1
    ).argmax(1)


def network(seed, width):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, width), nn.ReLU(), nn.Linear(width, 3))


def teach(seed, x, y, pool):
    teacher = network(seed, 64)
    opt = torch.optim.Adam(teacher.parameters(), lr=0.01)
    rng = torch.Generator().manual_seed(seed + 100)
    start = perf_counter()
    for _ in range(300):
        ids = torch.randint(len(x), (32,), generator=rng)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(teacher(x[ids]), y[ids]).backward()
        opt.step()
    elapsed = perf_counter() - start
    start = perf_counter()
    with torch.no_grad():
        logits = teacher(pool)
    return logits, dict(
        teacher_s=elapsed, label_s=perf_counter() - start, teacher_labels=len(x)
    )


def fit(model, cfg, seed):
    x, y = readings(256, 411)
    pool = readings(768, 412)[0]
    method = cfg["method"]
    logits, cost = None, {}
    inputs, labels = x, y
    if cfg.get("extra_labels"):
        u, v = readings(cfg["extra_labels"], 415)
        inputs, labels = torch.cat([x, u]), torch.cat([y, v])
        if method == "direct":
            x, y = inputs, labels
    if method != "direct":
        logits, cost = teach(seed, inputs, labels, pool)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    rng = torch.Generator().manual_seed(seed + 200)
    start = perf_counter()
    for _ in range(200):
        ids = torch.randint(len(x), (32,), generator=rng)
        extra = torch.randint(len(pool), (16,), generator=rng)
        opt.zero_grad(set_to_none=True)
        if method == "direct":
            loss = F.cross_entropy(model(x[ids]), y[ids])
        else:
            truth = F.cross_entropy(model(x[ids[:16]]), y[ids[:16]])
            output = model(pool[extra])
            targets = logits[extra]
            if method == "hard":
                imitation = F.cross_entropy(output, targets.argmax(1))
            else:
                t = cfg["temperature"]
                imitation = (
                    t * t * F.cross_entropy(output / t, (targets / t).softmax(1))
                )
            weight = cfg.get("weight", 0.5)
            loss = (1 - weight) * truth + weight * imitation
        loss.backward()
        opt.step()
    return dict(**cost, student_s=perf_counter() - start)


def experiment(cfg, split, folder, number):
    torch.set_num_threads(1)
    x, y = readings(768, 413 if split == "validation" else 414)
    gold = {f"{split}-{i}": k for i, k in enumerate(y.tolist())}
    records = []
    for seed in SEEDS["distill"]:
        model = network(seed, 12)
        path = folder / f"{number}-{seed}.pt"
        cost = {}
        if split == "validation":
            cost = fit(model, cfg, seed)
            torch.save(model.state_dict(), path)
        else:
            model.load_state_dict(torch.load(path, weights_only=True))
        answers = model(x).argmax(1).tolist()
        records.append(
            dict(
                seed=seed,
                answers=dict(zip(gold, answers, strict=True)),
                weights=hashlib.sha256(path.read_bytes()).hexdigest(),
                **cost,
            )
        )
    return gold, records, dict(device="cpu", steps=200, batch=32, train=256, pool=768)
