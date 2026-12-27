"""Run a named experiment once. Use a separate working directory for each study cycle."""

import argparse
import importlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

from audit import ROOT, SEEDS, compare_fits, digest, filename, load, recipes, validate


def run(study, number, root, final):
    plan = recipes(study)
    if not 1 <= number <= len(plan):
        raise ValueError("unknown trial")
    recipe = plan[number - 1]
    split = "test" if final else "validation"
    path = filename(root, study, number, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if final:
        lock = load(ROOT / "selection.json")[study]
        if number not in lock["rounds"] or digest(plan) != lock["recipes"]:
            raise ValueError("round or settings outside locked comparison")
        prior = load(filename(root, study, number, "validation"))
        validate(prior, study, number, "validation", recipe, prior["gold"])
    module = importlib.import_module(study)
    start = time.monotonic()
    gold, predictions, info = module.experiment(
        recipe["settings"], split, path.parent, number
    )
    if final and (gold.keys() & prior["gold"].keys()):
        raise ValueError("test overlaps validation")
    report = dict(
        study=study,
        number=number,
        recipe=recipe,
        split=split,
        gold=gold,
        predictions=predictions,
        cases=digest(gold),
        info=info,
        seconds=time.monotonic() - start,
        python=platform.python_version(),
        packages={pkg: version(pkg) for pkg in module.PACKAGES},
    )
    stats = validate(report, study, number, split, recipe, gold)
    if final:
        compare_fits(prior, report)
    if number != 1:
        baseline = filename(root, study, 1, split)
        if baseline.exists() and load(baseline)["gold"] != gold:
            raise ValueError("cases differ from baseline")
    with path.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(study, number, split, *stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=SEEDS)
    cli.add_argument("round", type=int)
    cli.add_argument("root", type=Path)
    cli.add_argument("--final-test", action="store_true")
    args = cli.parse_args()
    if args.study in ("routing", "distill", "search"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run(args.study, args.round, args.root.resolve(), args.final_test)
