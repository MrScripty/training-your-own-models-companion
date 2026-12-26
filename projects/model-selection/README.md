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

## Planned extension

Add `prepare.py`, `fit.py`, `evaluate.py` and `configs/` for TF-IDF logistic regression, ModernBERT, Qwen3 and LFM2. Require identical customer splits, label definitions and validation budgets. Compare macro F1, calibration, latency and peak memory on the same cases. The four-case illustration cannot establish which architecture wins.
