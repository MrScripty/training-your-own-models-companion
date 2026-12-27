"""Run one fixed prompt panel with a pinned pipeline."""
import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from diffusers import AutoencoderTiny, StableDiffusionPipeline, ZImagePipeline

ROOT = Path(__file__).resolve().parent
STUDY = json.loads((ROOT / "configs/study.json").read_bytes())
PROMPTS = [json.loads(line) for line in (ROOT / "prompts.jsonl").read_text().splitlines()]


def load(name, offline):
    repo, rev, _ = STUDY[name]
    kw = dict(revision=rev, local_files_only=offline, use_safetensors=True)
    if name == "sd":
        vae, sha = STUDY["vae"]
        decoder = AutoencoderTiny.from_pretrained(vae, revision=sha, local_files_only=offline,
                                                  torch_dtype=torch.float16, use_safetensors=True)
        return StableDiffusionPipeline.from_pretrained(
            repo, variant="fp16", vae=decoder, torch_dtype=torch.float16, **kw).to("cuda")
    pipe = ZImagePipeline.from_pretrained(repo, torch_dtype=torch.bfloat16, **kw)
    pipe.enable_model_cpu_offload()
    return pipe


def sample(args):
    args.out.mkdir(parents=True)
    pipe = load(args.name, args.offline)
    pipe.set_progress_bar_config(disable=True)
    size = STUDY["size"]

    def draw(text, seed):
        return pipe(prompt=text, height=size, width=size, num_inference_steps=STUDY[args.name][2],
                    guidance_scale=0., generator=torch.Generator("cpu").manual_seed(seed)).images[0]

    draw("a paper kite", 1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    records = []
    for prompt in PROMPTS:
        for seed in STUDY["seeds"]:
            start = time.perf_counter()
            img = draw(prompt["text"], seed)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            path = args.out / f"{prompt['id']}-{seed}.png"
            img.save(path)
            records.append(dict(file=path.name, seconds=elapsed,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print(path.name, elapsed, flush=True)
    result = dict(model=args.name, config=STUDY, prompts=PROMPTS, files=records,
                  python=platform.python_version(), device=torch.cuda.get_device_name(),
                  packages={p: version(p) for p in ("torch", "diffusers", "transformers", "accelerate")},
                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.out / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=["sd", "z"])
    cli.add_argument("out", type=Path)
    cli.add_argument("--offline", action="store_true")
    sample(cli.parse_args())
