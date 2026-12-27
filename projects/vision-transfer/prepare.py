"""Render two views of each synthetic metal washer. All images are generated locally."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
STUDY = json.loads((ROOT / "configs/study.json").read_bytes())
LABELS = ("intact", "chipped", "scratched")


def seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def render(part, view, label):
    """Keep geometry and finish fixed per object. Change pose, lighting and sensor noise."""
    obj = np.random.default_rng(seed(part))
    camera = np.random.default_rng(seed(f"{part}/{view}"))
    y, x = np.mgrid[:256, :256].astype(np.float32) - 127.5
    x -= camera.uniform(-12, 12)
    y -= camera.uniform(-12, 12)
    angle = camera.uniform(0, 2 * math.pi)
    u, v = x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)
    v /= camera.uniform(0.82, 1.0)
    radius = np.hypot(u, v)
    outer, inner = obj.uniform(79, 94), obj.uniform(23, 39)
    edge = np.minimum(outer - radius, radius - inner)
    if label == "chipped":
        edge = np.minimum(edge, np.hypot(u - outer, v) - obj.uniform(13, 23))
    metal = edge >= 0
    base = camera.uniform(38, 96) + 0.08 * x
    shade = camera.uniform(135, 188) + (x - y) / 5 + 5 * np.sin(radius * 1.6)
    shade += np.where(edge < 3, np.sign(x - y) * 38, 0)
    if label == "scratched":
        line = v - obj.uniform(-0.4, 0.4) * u - obj.uniform(44, 54)
        groove = np.abs(u) < obj.uniform(30, 49)
        shade = shade + groove * np.where(abs(line) < 2, -92, np.where(abs(line - 3) < 1.2, 55, 0))
    rgb = np.where(metal[..., None], shade[..., None] * obj.uniform(0.87, 1.12, 3), base[..., None])
    rgb += camera.normal(0, 4, rgb.shape)
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))


def inventory():
    rows = []
    for split, count in STUDY["objects_per_class"].items():
        for label in LABELS:
            for i in range(count):
                part = hashlib.sha256(f"washer-v1/{split}/{label}/{i}".encode()).hexdigest()[:16]
                for view in range(STUDY["views"]):
                    rows.append(dict(id=f"{part}-{view}", part=part, split=split, view=view, label=label))
    return rows


def prepare(out):
    out.mkdir(parents=True)
    rows = inventory()
    sheet = Image.new("RGB", (4 * 224, 3 * 224))
    for row in rows:
        path = out / (row["id"] + ".png")
        im = render(row["part"], row["view"], row["label"])
        im.save(path)
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for i, label in enumerate(LABELS):
        sample = [r for r in rows if r["label"] == label and r["split"] == "train"][:4]
        for col, row in enumerate(sample):
            with Image.open(out / (row["id"] + ".png")) as image:
                sheet.paste(image.crop((16, 16, 240, 240)), (col * 224, i * 224))
    sheet.save(out / "crops.png")
    raw = json.dumps(rows, indent=2) + "\n"
    (out / "cases.json").write_bytes(raw.encode())
    print(len(rows), "views, case digest", hashlib.sha256(raw.encode()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    prepare(cli.parse_args().out)
