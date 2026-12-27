"""Separate changes to weights from changes to running statistics in MobileNet."""

import hashlib
import sys

import numpy as np
import torch
from torch import nn
import washers
from audit import SEEDS

sys.path.insert(0, str(washers.ROOT))
from features import Classifier
from fit import batches, predict
from prepare import inventory, LABELS

PACKAGES = ["torch", "torchvision", "numpy", "pillow"]


def encode(rows):
    pixels = np.stack(
        [np.array(washers.image(r).crop((16, 16, 240, 240))) for r in rows]
    )
    x = torch.tensor(pixels, dtype=torch.float32).permute(0, 3, 1, 2) / 255
    x -= torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    x /= torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return x.cuda()


def fit(model, x, y, seed, cfg):
    groups = [{"params": model.head.parameters(), "lr": 0.003}]
    if cfg["tune"]:
        if cfg.get("last_only"):
            model.backbone.requires_grad_(False)
            model.backbone.features[-1].requires_grad_(True)
        groups.append(
            {"params": model.backbone.parameters(), "lr": cfg.get("rate", 0.00003)}
        )
    opt = torch.optim.AdamW(groups)
    model.train()
    if not cfg.get("statistics", cfg["tune"]):
        model.backbone.eval()
    for index in batches(list(range(len(x))), seed, cfg.get("steps", 48)):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x[index]), y[index])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    if cfg.get("recalibrate"):
        with torch.no_grad():
            for module in model.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.momentum = 1.0
            model.backbone.train()(x)
    return loss.item()


def experiment(cfg, split, folder, number):
    rows = list(washers.cases("vision", split, 12))
    images = encode(rows)
    train = [r for r in inventory() if r["split"] == "train"]
    if split == "validation":
        x = encode(train)
        y = torch.tensor([LABELS.index(r["label"]) for r in train], device="cuda")
    records = []
    torch.cuda.reset_peak_memory_stats()
    for seed in SEEDS["vision"]:
        torch.manual_seed(seed)
        model = Classifier("mobile", cfg["tune"]).cuda()
        path = folder / f"{number}-{seed}.pt"
        loss = None
        if split == "validation":
            loss = fit(model, x, y, seed, cfg)
            torch.save(model.state_dict(), path)
        else:
            model.load_state_dict(torch.load(path, weights_only=True))
        probs = predict(model, images)
        records.append(
            dict(
                seed=seed,
                loss=loss,
                weights=hashlib.sha256(path.read_bytes()).hexdigest(),
                answers={
                    r["id"]: LABELS[p.index(max(p))]
                    for r, p in zip(rows, probs, strict=True)
                },
            )
        )
    return (
        {r["id"]: r["label"] for r in rows},
        records,
        dict(
            device=torch.cuda.get_device_name(),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            backbone="MobileNetV3 Small IMAGENET1K_V1",
            batch=8,
            train_views=len(train),
        ),
    )
