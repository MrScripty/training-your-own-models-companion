"""Compare inspection policies on the same fixed camera observations."""
import json
from audit import SEEDS, digest, load

PACKAGES = ["torch", "transformers", "pillow", "numpy", "peft"]


def condition(text):
    try:
        obj = json.loads(text)
    except ValueError:
        return "review"
    for name in ("intact","chipped","scratched"):
        if obj == {"condition":name, "action":"pass" if name=="intact" else "hold"}:
            return name
    return "review"


def decide(votes, rule):
    if not votes:
        return "review"
    if rule == "agree":
        return votes[0] if len(set(votes)) == 1 else "review"
    raise ValueError(rule)


def experiment(cfg,split,folder,number):
    path = folder/f"observations-{split}.json"
    if not path.exists():
        from capture import measure
        obs = measure(folder,split)
        with path.open("x") as out:
            json.dump(obs,out,allow_nan=False)
            out.write("\n")
    obs = load(path)
    records = []
    for seed in SEEDS["inspection"]:
        reader = obs["readers"][str(seed)]
        answers = {}
        for part in obs["gold"]:
            votes = [condition(reader["texts"][f"{part}-{i}"]) for i in cfg["views"]]
            answers[part] = decide(votes,cfg["rule"])
        records.append(dict(seed=seed, weights=digest([reader["weights"],obs["encoder"]]),
                            answers=answers, missing=decide([],cfg["rule"])))
    return obs["gold"],records,dict(observations=digest(obs),device=obs["device"])
