"""Measure the camera and model outputs once, before trying inspection rules."""

import hashlib
import sys

import numpy as np
from PIL import Image, ImageFilter
import torch
from peft import PeftModel
from transformers import AutoModel

from audit import ROOT, SEEDS, load
import washers

SOURCE = ROOT.parent / "projects/multimodal-training"
sys.path.insert(0, str(SOURCE))
from render import batch, load as load_reporter


@torch.inference_mode()
def neighbors(paths, query):
    name, rev = washers.source.STUDY["models"]["dino"]
    net = (
        AutoModel.from_pretrained(name, revision=rev, use_safetensors=True)
        .eval()
        .cuda()
    )

    def features(images):
        values = []
        for i in range(0, len(images), 8):
            pixels = np.stack(
                [np.array(x.crop((16, 16, 240, 240))) for x in images[i : i + 8]]
            )
            x = torch.tensor(pixels, dtype=torch.float32).permute(0, 3, 1, 2) / 255
            x -= torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            x /= torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
            values.append(net(x.cuda()).last_hidden_state[:, 0].cpu())
        return torch.nn.functional.normalize(torch.cat(values))

    train = [r for r in washers.source.inventory() if r["split"] == "train"]
    gallery = features([washers.image(r) for r in train])
    sample = features(
        [Image.open(paths / (r["id"] + ".png")).convert("RGB") for r in query]
    )
    indices = (sample @ gallery.T).argsort(dim=1, descending=True, stable=True)[:, :9]
    return {
        row["id"]: [train[i]["label"] for i in order]
        for row, order in zip(query, indices.tolist(), strict=True)
    }


@torch.inference_mode()
def reports(path, rows, seed):
    adapter = SOURCE / f"runs/fit-{seed}"
    weights = hashlib.sha256(
        (adapter / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    if weights != load(adapter / "receipt.json")["digest"]:
        raise ValueError("changed inspection adapter")
    processor, base = load_reporter(False)
    model = PeftModel.from_pretrained(base, adapter).eval()
    texts = []
    for i in range(0, len(rows), 6):
        inputs = batch(processor, path, rows[i : i + 6]).to("cuda")
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=32)
        texts.extend(
            processor.batch_decode(
                ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
        )
    return dict(
        weights=weights,
        texts={r["id"]: s.strip() for r, s in zip(rows, texts, strict=True)},
    )


def measure(folder, split):
    path = folder / ("images-" + split)
    path.mkdir(parents=True, exist_ok=True)
    rows = list(washers.cases("inspection", split, 16))
    for row in rows:
        im = washers.image(row)
        if row["view"] == 0:
            im = im.filter(ImageFilter.GaussianBlur(1.2)).point(lambda v: v * 0.6)
        im.save(path / (row["id"] + ".png"))
    torch.cuda.reset_peak_memory_stats()
    data = dict(
        gold={r["part"]: r["label"] for r in rows},
        neighbors=neighbors(path, rows),
        readers={str(s): reports(path, rows, s) for s in SEEDS["inspection"]},
        checkpoint=load(SOURCE / "configs/run.json"),
        encoder=washers.source.STUDY["models"]["dino"],
        device=torch.cuda.get_device_name(),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    return data


def low_resolution(folder, split):
    """A 32-pixel camera feed enlarged to the normal input size."""
    path = folder / ("small-" + split)
    path.mkdir(parents=True, exist_ok=True)
    rows = [r for r in washers.cases("inspection", split, 16) if r["view"] == 0]
    for row in rows:
        original = folder / ("images-" + split) / (row["id"] + ".png")
        with Image.open(original) as im:
            im.resize((32, 32), Image.Resampling.BOX).resize(
                (256, 256), Image.Resampling.BILINEAR
            ).save(path / (row["id"] + ".png"))
    return dict(
        neighbors=neighbors(path, rows),
        readers={str(s): reports(path, rows, s) for s in SEEDS["inspection"]},
    )
