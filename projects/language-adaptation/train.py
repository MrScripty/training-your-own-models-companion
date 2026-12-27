"""Train a single family and seed in a new directory on a CUDA GPU."""
import argparse
import random

from pathlib import Path

import torch

from engine import MODELS, STUDY, environment, load, rows_for, stamp, synchronize, tensor_batch, write
from render import render


def batches(count, seed):
    rng = random.Random(seed)
    order = list(range(count))
    size = STUDY["batch"]
    if count % size:
        raise ValueError("the study requires full batches")
    while True:
        rng.shuffle(order)
        for offset in range(0, count, size):
            yield order[offset:offset + size]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=STUDY["seeds"], default=7)
    parser.add_argument("--method", choices=STUDY["rates"], default="lora")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    tok, model = load(args.family, args.method, args.offline)
    if args.method != "full":
        from peft import LoraConfig, get_peft_model
        rank = STUDY["rank"]
        model.requires_grad_(False)
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank,
                                                target_modules="all-linear", lora_dropout=0.0))
    model.config.use_cache = False
    if args.method == "full":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rows = rows_for("train")
    encoded = [render(tok, row, STUDY["limit"]) for row in rows]
    order = batches(len(rows), args.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=STUDY["rates"][args.method], foreach=False)
    steps = 2 if args.smoke else STUDY["steps"]
    model.train()
    torch.cuda.reset_peak_memory_stats()
    start = synchronize()
    curve, total, graded = [], 0, 0
    for step in range(1, steps + 1):
        batch = tensor_batch([encoded[i] for i in next(order)], tok.pad_token_id)
        count = int((batch["labels"] != -100).sum())
        if count == 0:
            raise ValueError("no graded tokens")
        total += int(batch["attention_mask"].sum())
        graded += count
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        curve.append(float(loss.detach()))
        if step == 1 or step % 12 == 0 or step == steps:
            print(args.family, args.method, args.seed, step, curve[-1], flush=True)
    seconds = synchronize() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.config.use_cache = True
    model.save_pretrained(args.out / "checkpoint")
    targets = sorted({n.split(".lora_A.")[0].split(".")[-1] for n, _ in model.named_parameters()
                      if ".lora_A." in n})
    write(args.out / "receipt.json", dict(family=args.family, revision=MODELS[args.family], method=args.method,
          seed=args.seed, steps=steps, batch=STUDY["batch"], tokens=total, graded=graded, targets=targets,
          trainable=sum(p.numel() for p in params), seconds=seconds, peak_mib=peak, loss=curve,
          environment=environment(), files=stamp()))


if __name__ == "__main__":
    main()
