"""Adapt only full-attention language queries and values."""
import argparse
import hashlib
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from peft import LoraConfig, get_peft_model
from prepare import CONFIG, rows
from render import batch, load


def digest(path):
    return hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()


def train(args):
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    cases = rows(args.data, "train")
    processor, base = load(args.offline)
    base.config.use_cache = False
    layers = [n for n, _ in base.named_modules() if ".language_model." in n
              and n.endswith(("self_attn.q_proj", "self_attn.v_proj"))]
    if len(layers) != 12:
        raise ValueError("check target modules")
    model = get_peft_model(base, LoraConfig(r=CONFIG["rank"], lora_alpha=CONFIG["alpha"],
                                            target_modules=layers)).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CONFIG["rate"], weight_decay=0)
    losses, graded = [], 0
    size = CONFIG["batch"]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(2 if args.smoke else CONFIG["steps"]):
        pos = step * size % len(cases)
        if pos == 0:
            rng.shuffle(cases)
        inputs = batch(processor, args.data, cases[pos:pos + size], True)
        graded += int((inputs.labels != -100).sum())
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(**inputs.to("cuda"), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.save_pretrained(args.out)
    report = dict(config=CONFIG, seed=args.seed, digest=digest(args.out), targets=layers,
                  seconds=elapsed, peak_mib=peak, loss=losses, graded=graded,
                  trainable=sum(p.numel() for p in params), device=torch.cuda.get_device_name(),
                  python=platform.python_version(), packages={p: version(p) for p in
                  ("torch", "peft", "transformers", "torchvision", "pillow")})
    (args.out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(elapsed, peak, losses[0], losses[-1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--seed", type=int, choices=CONFIG["seeds"], required=True)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    train(cli.parse_args())
