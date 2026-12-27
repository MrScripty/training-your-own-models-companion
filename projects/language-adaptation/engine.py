"""Common setup for training and generation. Checkpoints remain local."""
import hashlib
import json
import platform
import time
from importlib.metadata import version

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prepare import ROOT, fingerprint, generate

MODELS = json.loads((ROOT / "configs/models.json").read_bytes())
STUDY = json.loads((ROOT / "configs/study.json").read_bytes())


def write(path, content):
    with path.open("x") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def synchronize():
    torch.cuda.synchronize()
    return time.perf_counter()


def environment():
    return {"device": torch.cuda.get_device_name(), "python": platform.python_version(),
            "cuda": torch.version.cuda, "packages": {p: version(p) for p in
            ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors")}}


def rows_for(split):
    rows = generate()[split]
    if fingerprint(rows) != json.loads((ROOT / "receipts/split.json").read_bytes())[split]["sha256"]:
        raise ValueError("different split from the protocol")
    return rows


def stamp():
    files = ("engine.py", "render.py", "prepare.py", "train.py", "evaluate.py", "score.py", "protocol.md",
             "data/retention.json", "configs/models.json", "configs/study.json", "configs/split.json")
    return {file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest() for file in files}


def load(family, method, offline, checkpoint=None):
    repo, rev = MODELS[family]
    options = dict(revision=rev, local_files_only=offline, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(repo, **options)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(device_map={"": 0}, dtype=torch.bfloat16, use_safetensors=True)
    if method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                          bnb_4bit_compute_dtype=torch.bfloat16)
    if method == "full" and checkpoint:
        model = AutoModelForCausalLM.from_pretrained(checkpoint, **kwargs)
    else:
        if method == "full":
            kwargs["dtype"] = torch.float32
        model = AutoModelForCausalLM.from_pretrained(repo, **options, **kwargs)
        if checkpoint:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, checkpoint)
    return tokenizer, model


def tensor_batch(rows, pad):
    size = max(len(r["input_ids"]) for r in rows)
    data = {}
    for key, fill in (("input_ids", pad), ("labels", -100), ("attention_mask", 0)):
        data[key] = torch.tensor([r[key] + [fill] * (size - len(r[key])) for r in rows], device="cuda")
    return data
