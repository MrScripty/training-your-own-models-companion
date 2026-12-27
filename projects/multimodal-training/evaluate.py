"""Generate each complete panel from a single checkpoint in a fresh process."""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from prepare import CONFIG, MODES, pair, rows
from render import batch, load
from train import digest


@torch.inference_mode()
def evaluate(args):
    split = "test" if args.final_test else "validation"
    cases = rows(args.data, split)
    args.out.mkdir(parents=True)
    processor, model = load(args.offline)
    training = None
    if args.run:
        training = json.loads((args.run / "receipt.json").read_bytes())
        if (training["config"] != CONFIG or training["digest"] != digest(args.run)
                or len(training["loss"]) != CONFIG["steps"]):
            raise ValueError("unexpected weights or recipe")
        model = PeftModel.from_pretrained(model, args.run)
    model.eval()
    results = {}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for mode in MODES:
        images = pair(cases, mode)
        outputs = {}
        for i in range(0, len(cases), CONFIG["batch"]):
            chunk = images[i:i + CONFIG["batch"]]
            x = batch(processor, args.data, chunk).to("cuda")
            ids = model.generate(**x, do_sample=False, max_new_tokens=32)
            texts = processor.batch_decode(ids[:, x.input_ids.shape[-1]:], skip_special_tokens=True)
            for j, (image, text) in enumerate(zip(chunk, texts, strict=True)):
                outputs[cases[i+j]["id"]] = dict(image=image and image["id"], text=text.strip())
        results[mode] = outputs
        print(mode, time.perf_counter() - started, flush=True)
    receipt = dict(config=CONFIG, training=training, split=split, outputs=results,
                   seconds=time.perf_counter() - started, device=torch.cuda.get_device_name(),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--final-test", action="store_true")
    cli.add_argument("--offline", action="store_true")
    evaluate(cli.parse_args())
