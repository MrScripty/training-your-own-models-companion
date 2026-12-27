"""Teach the same Qwen adapter a second task, then ask for both forms."""

import hashlib
import json
import random
import sys

import torch
from peft import PeftModel

from audit import ROOT, SEEDS, load as read

SOURCE = ROOT.parent / "projects/language-adaptation"
sys.path.insert(0, str(SOURCE))
from engine import MODELS, load, rows_for, tensor_batch
from evaluate import predict, probes
from prepare import make_case
from render import RULE, mask

PACKAGES = ["torch", "transformers", "peft", "accelerate"]
INSTRUCTION = (
    'Return only compact JSON with keys "item","units","action" in that order. '
    'Use the final count. The action is "replace" if damaged, otherwise "refund".\n'
)
JOBS = {
    "validation": ["Shelf assembly", "Door sanding", "Bicycle repair"],
    "test": ["Cabinet fitting", "Pin counting", "Chair polishing"],
}


def returns(split):
    rng = random.Random({"train": 216, "validation": 217, "test": 218}[split])
    rows = []
    for i in range(96 if split == "train" else 24):
        item = rng.choice(["mug", "pad", "clip", "tray", "box", "tile"])
        units, before = rng.sample(range(1, 60), 2)
        reason = "damaged" if i % 2 else "wrong size"
        count = f"Initially {before}, corrected to {units}" if i % 4 < 2 else str(units)
        code = dict(train="R", validation="V", test="T")[split]
        text = (
            f"Batch {code}{i // 8 + 1}. Item {item}. Quantity {count}. Reason {reason}."
        )
        target = dict(item=item, units=units, action="replace" if i % 2 else "refund")
        rows.append((INSTRUCTION + text, json.dumps(target, separators=(",", ":"))))
    return rows


def samples(split):
    rng = random.Random(701 if split == "validation" else 702)
    old = [make_case(job, i, rng) for job in JOBS[split] for i in range(8)]
    result = {}
    for tag, rows in [
        ("old", [(RULE + r["message"], r["target"]) for r in old]),
        ("new", returns(split)),
    ]:
        for i, row in enumerate(rows):
            result[f"{tag}-{split}-{i}"] = row
    return result


def encode(tok, example):
    question, answer = example
    user = dict(role="user", content=question)

    def ids(turns, generate):
        return tok.apply_chat_template(
            turns,
            tokenize=True,
            enable_thinking=False,
            add_generation_prompt=generate,
            return_dict=False,
        )

    return mask(
        ids([user], True),
        ids([user, dict(role="assistant", content=answer)], False),
        tok.eos_token_id,
        256,
    )


def fit(model, tok, cfg, seed):
    if not cfg["steps"]:
        return 0
    rng = random.Random(seed)
    new = [encode(tok, r) for r in returns("train")]
    old = [encode(tok, (RULE + r["message"], r["target"])) for r in rows_for("train")]
    repeat = cfg.get("old", 0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.get("rate", 0.0002), foreach=False)
    model.train()
    tokens = 0

    def stream(data):
        while True:
            rng.shuffle(data)
            yield from data

    a, b = stream(new), stream(old)
    for _ in range(cfg["steps"]):
        selected = [next(a) for _ in range(6 - repeat)] + [
            next(b) for _ in range(repeat)
        ]
        batch = tensor_batch(selected, tok.pad_token_id)
        tokens += int(batch["attention_mask"].sum())
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    return tokens


def experiment(cfg, split, folder, number):
    panel = samples(split)
    rows = list(panel.values())
    records = []
    torch.cuda.reset_peak_memory_stats()
    for seed in SEEDS["language"]:
        torch.manual_seed(seed)
        original = SOURCE / f"runs/qwen-{seed}"
        meta = read(original / "receipt.json")
        if (meta["seed"], meta["revision"], meta["steps"], meta["method"]) != (
            seed,
            MODELS["qwen"],
            72,
            "lora",
        ):
            raise ValueError("wrong starting adapter")
        path = folder / f"{number}-{seed}"
        tok, base = load("qwen", "lora", False)
        tokens = 0
        if split == "validation":
            model = PeftModel.from_pretrained(
                base, original / "checkpoint", is_trainable=True
            )
            tokens = fit(model, tok, cfg, seed)
            model.save_pretrained(path)
        else:
            model = PeftModel.from_pretrained(base, path)
        model.eval()
        answers = []
        for i in range(0, len(rows), 8):
            answers.extend(
                s.strip() for s in predict(model, tok, [r[0] for r in rows[i : i + 8]])
            )
        records.append(
            dict(
                seed=seed,
                answers=dict(zip(panel, answers, strict=True)),
                tokens=tokens,
                weights=hashlib.sha256(
                    (path / "adapter_model.safetensors").read_bytes()
                ).hexdigest(),
                probes=probes(model, tok),
            )
        )
        del model, base
    return (
        {k: t for k, (_, t) in panel.items()},
        records,
        dict(
            device=torch.cuda.get_device_name(),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            checkpoint=MODELS["qwen"],
            batch=6,
            questions={k: q for k, (q, _) in panel.items()},
        ),
    )
