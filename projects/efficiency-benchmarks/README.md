# Which method fits the budget?

Start with the [protocol](protocol.md). These are two separate experiments. The first uses Qwen and the synthetic notes. The second is a CPU teaching example about the cost of making training targets. It cannot predict compression quality for Qwen.

## Replay the language decision

```sh
python measure.py
python summarize.py receipts --final-test
```

These commands use standard Python. Keep the sibling [language project](../language-adaptation/) in place. The first command calls its scorer against the archived answers from `1013c70`. For a new fit follow that project's two driver commands and pass `--root ../language-adaptation/runs/new` to measure.py. This avoids running the same expensive grid twice. The [profiles](receipts/profiles.json) include the two individual optimizer-loop times.

| Qwen recipe | Train MiB | Generation MiB | Slower median ms | Below 5000 MiB and 900 ms | Below 4000 MiB and 1100 ms |
|---|---:|---:|---:|---|---|
| Full | 10303 | 1298 | 533 | No | No |
| LoRA | 4334 | 1318 | 779 | Yes | No |
| NF4 QLoRA | 3522 | 713 | 1045 | No | Yes |

The larger peaks and slower medians summarize two seeds. All six fits passed the note and regression checks. All fit on the shared card. The memory figures are allocated tensor peaks in separate processes. Solo latency is from six warm messages per seed. The limits are illustrative. The full run used FP32 storage, BF16 autocast and activation checkpointing. Adapter training used a BF16 base or quantized weights with BF16 compute. The learning rates differ. Full generation reloaded BF16 weights. A memory saving need not speed up decoding.

## Repeat the teacher experiment

Use a fresh Python 3.14 environment. Run from this directory. Validation and test use separate commands and outputs. The optional Tuldok replay scores the saved CPU fits. Validate it with `python -m tuldok_project check project --json`.

```sh
python -m pip install -r requirements.txt
python -m unittest test_study
python distill.py runs/validation
python summarize.py runs
python distill.py runs/test --validation runs/validation
python summarize.py runs --final-test
```

The [locked decision](receipts/choice.json) at `718a16c` chose hard over soft imitation but neither improved on the direct student. The [test replay](receipts/distillation.json) retained that ordering. Mean accuracy was 0.891 for the teacher, 0.797 for direct, 0.786 for hard and 0.769 for soft. Keep direct training. The teacher knows only the same 256 labeled cases. Its errors can become student targets. The extra readings and the smaller number of true labels per batch both change relative to direct training. Only the two imitation methods match the pool inputs step for step.

The teacher line reports its fit. Each imitation cost adds teacher fit and labeling time to student fitting. If a teacher already exists, count only the new labeling cost alongside the student. Inspect `label_seconds` separately in the training record. All data come from the local generator under the repository license.

See [the private Pumas comparison](serving.md) for the optional embedding route. Install `requirements-serve.txt` to run the full test suite with `python -m unittest`. This check uses MiniLM separately from the two training experiments.
