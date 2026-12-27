"""Format batches with the checkpoint's native image tokens and assistant prefix."""
import json

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from prepare import CONFIG, target

PROMPT = ('Inspect this washer. Return only JSON with keys "condition" (intact, chipped or '
          'scratched) and "action" (pass if intact, hold otherwise).')


def load(offline):
    if offline:
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
    kw = dict(revision=CONFIG["revision"], local_files_only=offline, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(CONFIG["repo"], **kw)
    model = AutoModelForImageTextToText.from_pretrained(
        CONFIG["repo"], use_safetensors=True, dtype=torch.bfloat16, **kw)
    return processor, model.to("cuda")


def batch(processor, data, cases, training=False):
    messages = []
    for row in cases:
        content = []
        if row:
            with Image.open(data / (row["id"] + ".png")) as image:
                content.append(dict(type="image", image=image.convert("RGB")))
        content.append(dict(type="text", text=PROMPT))
        messages.append([dict(role="user", content=content)])

    def encode(prompt):
        return processor.apply_chat_template(
            messages, add_generation_prompt=prompt, enable_thinking=False,
            tokenize=True, processor_kwargs={"padding": True}, return_dict=True, return_tensors="pt")

    prefix = encode(True)
    if not training:
        return prefix
    for msg, row in zip(messages, cases, strict=True):
        answer = json.dumps(target(row["label"]), separators=(",", ":"))
        msg.append(dict(role="assistant", content=answer))
    full = encode(False)
    labels = torch.full_like(full.input_ids, -100)
    for i, text in enumerate(full.input_ids):
        positions = full.attention_mask[i].nonzero().flatten()
        start = prefix.input_ids[i][prefix.attention_mask[i].bool()]
        ids = text[positions]
        if not torch.equal(ids[:len(start)], start) or len(ids) > 256:
            raise ValueError("assistant boundary or context changed")
        stop = (ids[len(start):] == processor.tokenizer.eos_token_id).nonzero().flatten()
        if len(stop) != 1 or stop.item() == 0:
            raise ValueError("missing answer or terminator")
        keep = positions[len(start):len(start) + stop.item() + 1]
        labels[i, keep] = text[keep]
    full["labels"] = labels
    return full
