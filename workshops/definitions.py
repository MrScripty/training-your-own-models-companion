"""Write the optional CPU replay definitions from the frozen experiments."""

import json

from audit import ROOT, SEEDS, load, recipes


def definitions():
    locks = load(ROOT / "selection.json")
    for name in SEEDS:
        for i in [*range(1, len(recipes(name)) + 1), None]:
            tag = f"{i:02}" if i else "final"
            command = ["python", "walk.py", name]
            command += ["--round", str(i)] if i else ["--final-test"]
            sources = {
                "walk.py",
                "audit.py",
                "selection.json",
                f"recipes/{name}.json",
                f"notes/{name}.json",
            }
            base = f"records/{name}/"
            for k in {1, i} if i else locks[name]["rounds"]:
                sources.add(base + f"{k:02}-validation.json")
                if not i:
                    sources.add(base + f"{k:02}-test.json")
            if name == "inspection":
                sources.add("inspection.py")
                split = "validation" if i else "test"
                sources.add(base + f"observations-{split}.json")
                if not i or recipes(name)[i - 1]["settings"].get("tiny"):
                    sources.add(base + f"reduced-{split}.json")
            run = dict(
                environment="environments/cpu",
                command=command + ["--out", "{output}/decision.json"],
                sources=sorted(sources),
                outputs=dict(decision=dict(path="decision.json", role="file")),
            )
            yield (
                ROOT / "project" / "steps" / f"{name}-{tag}.json",
                dict(
                    format="tuldok_definition_v1",
                    kind="step",
                    title=f"{name.title()} {tag}",
                    run=run,
                ),
            )


if __name__ == "__main__":
    for path, definition in definitions():
        path.write_text(json.dumps(definition, indent=2) + "\n")
