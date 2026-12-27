"""Score an untouched model or one local checkpoint. Defaults to validation."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from transformers import GenerationConfig

from engine import MODELS, STUDY, environment, load, rows_for, stamp, synchronize, write
from prepare import ROOT
from render import RULE
from score import score


def prompt(tok, content):
    return tok.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.inference_mode()
def predict(model, tok, texts):
    inputs = tok([prompt(tok, text) for text in texts], padding=True, add_special_tokens=False,
                 return_tensors="pt").to("cuda")
    config = GenerationConfig(do_sample=False, max_new_tokens=STUDY["max_new_tokens"],
                              eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    ids = model.generate(**inputs, generation_config=config)
    answers = ids[:, inputs["input_ids"].shape[1]:]
    return tok.batch_decode(answers, skip_special_tokens=True, clean_up_tokenization_spaces=False)


@torch.inference_mode()
def probes(model, tok):
    questions = json.loads((ROOT / "data/retention.json").read_bytes())
    texts = [prompt(tok, f"{q}\nA. {a}\nB. {b}\nReply only A or B.") for q, a, b, _ in questions]
    batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    choices = [tok.encode(x, add_special_tokens=False) for x in ("A", "B")]
    if any(len(x) != 1 for x in choices):
        raise ValueError("expected one token per choice")
    logits = model(**batch, use_cache=False).logits[:, -1, [x[0] for x in choices]]
    predicted = ["AB"[x] for x in logits.argmax(-1).tolist()]
    return dict(choices=predicted, correct=sum(p == q[-1] for p, q in zip(predicted, questions, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--four-bit", action="store_true", help="untouched NF4 baseline")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    method, seed, checkpoint = ("qlora" if args.four_bit else "lora"), None, None
    if args.run:
        if args.four_bit:
            parser.error("the checkpoint determines the storage format")
        training = json.loads((args.run / "receipt.json").read_bytes())
        if training["family"] != args.family or training["files"] != stamp():
            parser.error("model or experiment files differ from training")
        if args.final_test and training["steps"] != STUDY["steps"]:
            parser.error("a smoke checkpoint cannot open test")
        method, seed, checkpoint = training["method"], training["seed"], args.run / "checkpoint"
    split = "test" if args.final_test else "validation"
    args.out.mkdir(parents=True)
    torch.manual_seed(0)
    tok, model = load(args.family, method, args.offline, checkpoint)
    model.eval()
    rows = rows_for(split)
    predict(model, tok, [RULE + rows_for("train")[0]["message"]])
    torch.cuda.reset_peak_memory_stats()
    times = []
    for row in rows[::8]:
        start = synchronize()
        predict(model, tok, [RULE + row["message"]])
        times.append(1000 * (synchronize() - start))
    answers = {}
    start = synchronize()
    for i in range(0, len(rows), 8):
        batch = rows[i:i + 8]
        replies = predict(model, tok, [RULE + row["message"] for row in batch])
        answers.update({r["id"]: a.strip() for r, a in zip(batch, replies, strict=True)})
    seconds = synchronize() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    metrics = score(rows, answers)
    retention = probes(model, tok)
    recipe = method if checkpoint else ("base4" if args.four_bit else "base")
    print(args.family, recipe, seed, split, metrics, retention["correct"], flush=True)
    write(args.out / "receipt.json", dict(family=args.family, revision=MODELS[args.family], method=recipe,
          seed=seed, split=split, scores=metrics, retention=retention, solo_ms=times, median_ms=median(times),
          peak_mib=peak, batch_seconds=seconds, environment=environment(), files=stamp()))
    write(args.out / "answers.json", answers)


if __name__ == "__main__":
    main()
