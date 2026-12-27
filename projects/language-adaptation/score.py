"""Literal field fidelity and a separate unsupported-token diagnostic."""
import re
from statistics import mean

from prepare import NAMES, DAYS

NOTE = re.compile(r"(?P<job>[^:\n]+): (?P<status>done|partly done|blocked)\. "
                  r"(?P<result>[^.\n]+)\. Next step: (?P<plan>[^.\n]+)\.")
MENTION = re.compile(r"\b(?:\d+|" + "|".join(NAMES + DAYS) + r")\b", re.I)


def check(row, answer):
    answer = answer.strip()
    match = NOTE.fullmatch(answer)
    fields = match.groupdict() if match else {}
    tokens = lambda s: {t.lower() for t in MENTION.findall(s)}
    return dict(exact=answer == row["target"], format=bool(match),
                extra=bool(tokens(answer) - tokens(row["target"])),
                **{k: fields.get(k) == v for k, v in row["fields"].items()})


def score(rows, predictions):
    expected = {row["id"] for row in rows}
    if len(expected) != len(rows) or expected != set(predictions):
        raise ValueError("case IDs do not match")
    checks = [check(r, predictions[r["id"]]) for r in rows]
    result = {k: mean(c[k] for c in checks) for k in checks[0]}
    result["uncertain_plan"] = mean(c["plan"] for r, c in zip(rows, checks) if r["kind"] == "uncertain")
    result["corrected_result"] = mean(c["result"] for r, c in zip(rows, checks) if r["corrected"])
    return result
