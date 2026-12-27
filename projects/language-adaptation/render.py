"""Audit prompt boundaries before comparing supervised training across chat models."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IGNORE = -100
RULE = ("Rewrite the message as a status note. Use '<Job>: <status>. <Result>. Next step: <plan>.' "
        "Status is done, partly done or blocked. Use corrected counts. If a plan is uncertain or missing, "
        "write 'not agreed'. Do not invent dates.\n\n")


def mask(prompt, full, stop, limit):
    if not prompt or full[:len(prompt)] != prompt:
        raise ValueError("the full turn does not begin with the generation prompt")
    tail = full[len(prompt):]
    if tail.count(stop) != 1 or tail[0] == stop:
        raise ValueError("expected a nonempty answer and exactly one stop")
    answer = tail[:tail.index(stop) + 1]
    ids = prompt + answer
    if len(ids) > limit:
        raise ValueError("the context would cut the answer or its stop")
    return {"input_ids": ids, "labels": [IGNORE] * len(prompt) + answer, "attention_mask": [1] * len(ids)}


def render(tokenizer, row, limit):
    if any(t in row[field] for t in tokenizer.all_special_tokens for field in ("message", "target")):
        raise ValueError("a probe contains a reserved token")
    messages = [{"role": "user", "content": RULE + row["message"]}]
    target = row["target"]

    def tokens(turns, generate):
        return tokenizer.apply_chat_template(turns, tokenize=True, enable_thinking=False,
                                             add_generation_prompt=generate, return_dict=False)

    prompt = tokens(messages, True)
    full = tokens(messages + [{"role": "assistant", "content": target}], False)
    result = mask(prompt, full, tokenizer.eos_token_id, limit)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decode(result["input_ids"][len(prompt):-1]) != target:
        raise ValueError("supervised text differs from target")
    if decode(full[len(result["input_ids"]):]).strip():
        raise ValueError("unexpected content after stop")
    return result


def audit(offline=False, limit=256):
    import transformers

    configs = ROOT / "configs/models.json"
    probes = ROOT / "data/probes.json"
    output = {"transformers": transformers.__version__, "limit": limit, "models": {},
              "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), configs, probes)}}
    for name, (model, revision) in json.loads(configs.read_bytes()).items():
        tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision,
                                                               trust_remote_code=False, local_files_only=offline)
        if not tokenizer.chat_template:
            raise ValueError(f"{model} needs its original chat template. Check the cached snapshot.")
        rows = []
        for row in json.loads(probes.read_bytes()):
            example = render(tokenizer, row, limit)
            labels = example["labels"]
            prompt = labels.count(IGNORE)
            rows.append(dict(case=row["id"], prompt=prompt, graded=len(labels) - prompt, total=len(labels),
                             ids_sha256=hashlib.sha256(json.dumps(example["input_ids"]).encode()).hexdigest()))
        output["models"][name] = dict(checkpoint=model, revision=revision, stop=tokenizer.eos_token_id, rows=rows)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()
    result = audit(args.offline, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    for key, info in result["models"].items():
        print(key, "stop", info["stop"], "graded", sum(row["graded"] for row in info["rows"]))
