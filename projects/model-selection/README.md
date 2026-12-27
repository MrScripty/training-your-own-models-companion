# Which router should handle a customer request?

From this directory run `python3 -m unittest` and `python3 compare.py runs/first`. Use a fresh directory for each repeat. The script refuses to replace a comparison.

Five invented training messages come from four customers. The two messages from customer a stay together. Each of four other customers supplies one validation case. The majority rule always predicts refund. The second method copies the label from the training message with the most shared words. The first message wins a tie.

The majority rule gets two cases right. Word overlap gets three. For customer g, “cannot sign in” shares no words with any training message. Both methods predict refund. Try adding a sign-in example to training from another customer. Once you have looked at g, improvement on g is a development check. Keep new customers for the final evaluation.

## Optional Tuldok check

With [Tuldok](https://github.com/MrScripty/Tuldok/tree/1b3d8952) importable, run the following from this directory.

```sh
python3 -m tuldok_project check project --json
```

The manifest sets this directory as the code root. The CPU step tracks `compare.py`, including the small dataset inside it. It passes the managed output directory to the same script and declares `comparison.json`. Add any future imported helpers to `sources`. The check validates definitions. A managed build still needs a configured Tuldok installation and a Python 3.12 CPU environment.

## Compare five methods

Work in this directory. To check the published study, use only Python 3.12 or newer. No data downloads are needed.

```sh
python3 replay.py
mkdir -p runs
python3 replay.py --export runs/paired.csv
```

Replay reconstructs the split, checks the run identities, matches predictions by ID and recalculates the [decision](protocol.md). It reads the saved test outcomes. For a new blind study, freeze your protocol before reading them and reserve new cases.

To train on CPU in Linux, use a clean Python 3.14 environment. The classical methods need only `requirements.txt`. For all five use the commands below. The recorded run used PyTorch 2.15.0+cu134 with GPU visibility disabled. Use the appropriate PyTorch wheel for your system. The first run downloads three pretrained checkpoints. Review the [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base), [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) and [LiquidAI](https://huggingface.co/LiquidAI/LFM2-350M/blob/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e/LICENSE) terms before use. Revisions are fixed in [study.json](configs/study.json).

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-features.txt
python prepare.py runs/split
for method in majority tfidf modernbert qwen lfm
do
  python fit.py runs/split "$method" runs/dev
done
python evaluate.py runs/split runs/dev
```

Read the validation report and preserve it. Use the following separate commands only for the final comparison. They refit each fixed head on training cases and verify the validation decision before scoring. Use fresh output paths for subsequent experiments.

```sh
for method in majority tfidf modernbert qwen lfm
do
  python fit.py runs/split "$method" runs/holdout --final runs/dev/report.json
done
python evaluate.py runs/split runs/holdout --final runs/dev/report.json
```

See [the run record](receipts/routing/README.md) and [data notes](data/README.md). Add `--offline` to each fit command to use already cached weights. The scripts load the backbone and leave unused language model heads behind. No pretrained weight is updated.

The optional Tuldok steps `prepare`, `majority` and `tfidf` cover the fixed split and classical validation path. They require the declared Python environments. The transformer and final evaluations use the Python commands above. The final split is never requested by a managed scoring step.
