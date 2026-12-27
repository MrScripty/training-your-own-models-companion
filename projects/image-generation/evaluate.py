"""Assemble a blind sheet before reading any model scores."""
import argparse
import csv
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/study.json").read_bytes())
PROMPTS = [json.loads(line) for line in (ROOT / "prompts.jsonl").read_text().splitlines()]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(root):
    rows = []
    names = [f"{p['id']}-{s}.png" for p in PROMPTS for s in CONFIG["seeds"]]
    for key in ("sd", "z"):
        run = json.loads((root / key / "receipt.json").read_bytes())
        if (run["model"] != key or run["config"] != CONFIG or run["prompts"] != PROMPTS
                or [r["file"] for r in run["files"]] != names):
            raise ValueError("different model, configuration or panel")
        rows.extend(dict(model=key, **r) for r in run["files"])
    random.Random(98).shuffle(rows)
    return rows


def prepare(root, cards, out):
    import numpy as np
    from PIL import Image, ImageDraw

    def small(im):
        return np.array(im.convert("RGB").resize((64, 64), Image.Resampling.BOX), dtype=np.float32)/255

    files = sorted(cards.glob("*.png"))
    if len(files) != 192:
        raise ValueError("expected the chapter's training cards")
    references = np.stack([small(Image.open(f)) for f in files])
    rows = panel(root)
    sheet = Image.new("RGB", (4*288, 6*318), "white")
    pen = ImageDraw.Draw(sheet)
    vectors = {}
    for i, row in enumerate(rows):
        path = root / row["model"] / row["file"]
        if checksum(path) != row["sha256"]:
            raise ValueError("image changed")
        with Image.open(path) as im:
            x, y = (i % 4)*288, (i // 4)*318
            sheet.paste(im.resize((288, 288)), (x, y))
            pen.text((x+10, y+290), f"{i+1:02}   {path.stem.split('-')[0]}", fill="black", font_size=19)
            vector = small(im)
        gaps = np.sqrt(np.mean((references - vector)**2, axis=(1, 2, 3)))
        row.update(nearest=files[gaps.argmin()].name, distance=float(gaps.min()))
        vectors.setdefault((row["model"], path.stem.split("-")[0]), []).append(vector)
    pairs = {m: [float(np.sqrt(np.mean((a-b)**2))) for (key, _), group in vectors.items()
                 if key == m for a, b in combinations(group, 2)] for m in ("sd", "z")}
    out.mkdir(parents=True)
    sheet.save(out / "blind.jpg", quality=93)
    data = dict(rows=rows, pairs=pairs, sheet=checksum(out / "blind.jpg"),
                cards={p.name: checksum(p) for p in files})
    (out / "measurements.json").write_text(json.dumps(data, indent=2) + "\n")
    with (out / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "content", "presentation", "note"])
        writer.writerows([i+1, "", "", ""] for i in range(len(rows)))


def tally(rows, marks, pairs):
    if len(rows) != 24 or [m["id"] for m in marks] != [str(i+1) for i in range(24)]:
        raise ValueError("expected 24 marks in sheet order")
    for m in marks:
        if any(m[k] not in ("0", "1") for k in ("content", "presentation")):
            raise ValueError("enter 0 or 1 for each mark")
    report = {}
    for model in ("sd", "z"):
        group = [(r, m) for r, m in zip(rows, marks) if r["model"] == model]
        successes = [r["file"] for r, m in group if m["content"] == m["presentation"] == "1"]
        covered = {n.split("-")[0] for n in successes}
        report[model] = dict(content=sum(int(m["content"]) for _, m in group),
            presentation=sum(int(m["presentation"]) for _, m in group), both=len(successes),
            passes=len(successes) >= 9 and len(covered) == 4,
            median_s=median(r["seconds"] for r, _ in group), variation=mean(pairs[model]),
            min_distance=min(r["distance"] for r, _ in group))
    return report


def replay(root):
    details = json.loads((root / "measurements.json").read_bytes())
    rows = details["rows"]
    if checksum(root / "blind.jpg") != details["sheet"]:
        raise ValueError("wrong sheet")
    for orig, enriched in zip(panel(root), rows, strict=True):
        if not orig.items() <= enriched.items():
            raise ValueError("wrong sample")
    with (root / "scores.csv").open() as stream:
        return tally(rows, list(csv.DictReader(stream)), details["pairs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--cards", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.cards:
        if args.out is None:
            cli.error("supply --out with --cards")
        prepare(args.root, args.cards, args.out)
    else:
        result = json.dumps(replay(args.root), indent=2, allow_nan=False)
        print(result)
        if args.out:
            with args.out.open("x") as stream:
                stream.write(result + "\n")
