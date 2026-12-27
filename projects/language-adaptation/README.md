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

## Repeat the work-order study

Read the [protocol](protocol.md), [generated data notes](data/README.md) and [fixed recipes](configs/study.json). The archive scorer only needs Python. It checks the same code, configurations, cases and scores against each record.

```sh
python study.py receipts/work-orders
python study.py receipts/work-orders --final-test
```

For a new run install the CUDA training dependencies in the same virtual environment. Use the environment's interpreter for the driver because it launches every subprocess with that interpreter. Choose a fresh root for each independent study. An interrupted run can reuse complete results under that root.

```sh
python -m pip install -r requirements-train.txt
python prepare.py runs/data --templates
python study.py runs/new --run
# Record the validation decision and leave the fitted checkpoints alone.
python study.py runs/new --run --final-test
```

Our run used cached weights with `--offline` and `--queue /path/to/gpu.sh` on both driver calls. A queue wrapper executes the command in its arguments. The optional `--archive` takes a new directory for validation and the same directory for test. Keep it separate from the training root. It copies small receipts and answers without weights. The LFM2 experiment used the PyTorch fallback for causal convolution. The first attempt to launch test used a system interpreter without torch. No model ran until we switched back to the training environment.

## What the holdout can tell you

The validation grid at `e07f600` went to test unchanged. All four untouched baselines scored zero complete matches. Look at Qwen's [first answer](receipts/work-orders/qwen-base-test/answers.json). It copied both the initial number and its correction, repeated an unconfirmed plan and left the job placeholder in place. Even an accurate paraphrase would lose exact credit.

All ten adapted checkpoints matched every one of the 48 test references and passed the small retention guard. No extra mentions were detected. A new job title in a familiar sentence is easy here. A different writer, unfamiliar action or malformed note has yet to be tried. These are six held-out jobs, each with eight related notes. Running another seed adds no new jobs.

| Recipe | Training tokens per fit | Correct probes out of 12, seeds 7 and 19 | Peak training MiB, larger run rounded |
|---|---:|---|---:|
| Qwen LoRA | 53577 | 9, 10 | 4334 |
| LFM2 LoRA | 53337 | 8, 8 | 2184 |
| SmolLM2 LoRA | 63729 | 6, 6 | 2779 |
| Qwen full | 53577 | 11, 12 | 10303 |
| Qwen QLoRA | 53577 | 10, 8 | 3522 |

Use the [per-run records](receipts/work-orders/test.json) for unrounded peaks, graded tokens, elapsed times and latency. The matching untouched probe counts were 8, 7 and 6 respectively for Qwen, LFM2 and SmolLM2. Four-bit Qwen got 6. Those questions are fixed checks, too few to establish general improvement. LFM2 is a reasonable first trial under a small memory budget. Match a fresh sample of your own notes before committing.
