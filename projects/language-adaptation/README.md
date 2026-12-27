# Does the recipe travel?

Before training on a new model, print the part of the conversation that receives a gradient. Does it include the question? Does it end before the answer is finished?

## Check the boundary

Four original [development messages](data/probes.json) exercise corrected counts, a blocker, an uncertain action and a commitment without a date. They are teaching fixtures under this repository's license. Keep them out of the final evaluation.

From this directory, use Python 3.14 in an isolated environment.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python render.py runs/first.json
CHECK_CACHED_TEMPLATES=1 python -m unittest
```

The first command that runs the renderer downloads tokenizer assets for [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B), [LFM2](https://huggingface.co/LiquidAI/LFM2-350M) and [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) at [fixed revisions](configs/models.json). Read their terms first. No model weights are needed. Use a fresh output path. For offline replay include the LFM2 file `chat_template.jinja` in the cache. A partial snapshot with just the JSON files failed this check.

Each tokenizer renders the user prompt twice, once ready for generation and once with the target supplied. We require the full sequence to begin with exactly the generation IDs. The prompt gets labels of −100. Every answer token and the assistant stop receive labels. The model performs the causal shift during training. A missing stop, mismatched prefix or overlong sequence stops the run. Qwen thinking is disabled. Native template defaults such as a system prompt can still change the token budget.

## What happened

[CPU audit](receipts/templates.json), December 26, 2026, Linux x86-64, Python 3.14.7, Transformers 5.22.2. We ran `python render.py runs/audit.json --offline` against cached tokenizers. The check is deterministic and uses no random seed.

| Tokenizer | Assistant stop ID | Graded tokens across four answers | Longest sequence |
|---|---:|---:|---:|
| Qwen3 | 151645 | 97 | 126 |
| LFM2 | 7 | 97 | 126 |
| SmolLM2 | 2 | 99 | 152 |

Predict which of the three passes a 128-token limit. Then run `python render.py runs/short.json --offline --limit 128`. The run rejects the first overlong sequence and writes no partial report. Count tokens before choosing a shared context.

## Optional Tuldok step

Run `python -m tuldok_project check project --json` with Tuldok available. The step uses offline mode. Populate the managed environment's cache with the three pinned snapshots before requesting a run. Keep that cache immutable during comparison. Tuldok tracks the revision list and local sources. It cannot detect arbitrary edits inside an external cache. Compare the output digests against the archived audit.

## Still to measure

Compare untouched and adapted models on exact fields, unsupported additions and retained abilities. Use held-out jobs, inspect adapter targets, hold tuning effort constant and report actual tokens per family. These checks establish which answer tokens would be trained. They give no evidence yet about model quality.

Follow the [experiment guide](../../docs/experiments.md).
