"""Run the fixed grid, archive small records and independently recheck them."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from prepare import ROOT, generate
from score import score

STUDY = json.loads((ROOT / "configs/study.json").read_bytes())
MODELS = json.loads((ROOT / "configs/models.json").read_bytes())


def grid():
    for family in MODELS:
        yield family + "-base", family, "base", None
        for seed in STUDY["seeds"]:
            yield f"{family}-{seed}", family, "lora", seed
    yield "qwen-base4", "qwen", "base4", None
    for method in ("full", "qlora"):
        for seed in STUDY["seeds"]:
            yield f"{method}-{seed}", "qwen", method, seed


def run(args):
    prefix = ([args.queue] if args.queue else []) + [sys.executable]
    common = ["--offline"] if args.offline else []
    split = "test" if args.final_test else "validation"
    if args.final_test:
        summarize(args.root, "validation")
    for name, family, method, seed in grid():
        train = args.root / name
        if seed and not (train / "receipt.json").exists():
            if args.final_test:
                raise ValueError("validation checkpoint missing")
            subprocess.run(prefix + ["train.py", family, str(train), "--seed", str(seed),
                                     "--method", method] + common, check=True, cwd=ROOT)
        output = args.root / f"{name}-{split}"
        if (output / "answers.json").exists():
            continue
        opts = ["--run", str(train)] if seed else (["--four-bit"] if method == "base4" else [])
        if args.final_test:
            opts.append("--final-test")
        subprocess.run(prefix + ["evaluate.py", family, str(output)] + common + opts, check=True, cwd=ROOT)
    return summarize(args.root, split)


def verify(record, family, method, seed):
    if (record["family"], record["revision"], record["method"], record["seed"]) != (
            family, MODELS[family], method, seed):
        raise ValueError("different family, revision, recipe or seed")
    for path, expected in record["files"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed experiment file {path}")


def summarize(folder, split):
    rows = generate()[split]
    questions = json.loads((ROOT / "data/retention.json").read_bytes())
    summary = {}
    for name, family, method, seed in grid():
        path = folder / f"{name}-{split}"
        evaluation = json.loads((path / "receipt.json").read_bytes())
        verify(evaluation, family, method, seed)
        answers = json.loads((path / "answers.json").read_bytes())
        scores = score(rows, answers)
        if scores != evaluation["scores"] or evaluation["split"] != split:
            raise ValueError("saved evaluation differs from recomputed result")
        kept = sum(a == q[-1] for a, q in zip(evaluation["retention"]["choices"], questions, strict=True))
        if kept != evaluation["retention"]["correct"]:
            raise ValueError("retention count differs")
        summary[name] = dict(**scores, retained=kept, median_ms=evaluation["median_ms"],
                             inference_mib=evaluation["peak_mib"])
        if seed:
            train = json.loads((folder / name / "receipt.json").read_bytes())
            verify(train, family, method, seed)
            if train["steps"] != STUDY["steps"] or train["batch"] != STUDY["batch"]:
                raise ValueError("budget mismatch")
            reference = "qwen-base4" if method == "qlora" else family + "-base"
            summary[name].update(seconds=train["seconds"], train_mib=train["peak_mib"],
                                 tokens=train["tokens"], graded=train["graded"], trainable=train["trainable"],
                                 passed=(scores["exact"] >= 0.8 and scores["extra"] <= 0.05
                                         and kept >= summary[reference]["retained"] - 1))
    return summary


def archive(source, destination, split):
    summary = summarize(source, split)
    destination.mkdir(parents=True, exist_ok=True)
    for name, _, _, seed in grid():
        for suffix in (["", "-" + split] if seed else ["-" + split]):
            sub = name + suffix
            (destination / sub).mkdir(exist_ok=True)
            for f in (["receipt.json", "answers.json"] if suffix else ["receipt.json"]):
                src, dst = source / sub / f, destination / sub / f
                if dst.exists():
                    if dst.read_bytes() != src.read_bytes():
                        raise ValueError("archive conflict")
                else:
                    shutil.copyfile(src, dst)
    with (destination / (split + ".json")).open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--queue", help="absolute path of an optional command wrapper")
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--final-test", action="store_true")
    args = cli.parse_args()
    args.root = args.root.resolve()
    split = "test" if args.final_test else "validation"
    if args.run:
        run(args)
    if args.archive:
        archive(args.root, args.archive, split)
    result = summarize(args.root, split)
    for key, row in result.items():
        print(f"{key:14} exact {row['exact']:.3f}  extra {row['extra']:.3f}  probes {row['retained']:2d}",
              row.get("passed", "baseline"))
