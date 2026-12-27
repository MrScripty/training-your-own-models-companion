# Does the picture change the answer?

Render the same original washers as [vision transfer](../vision-transfer/). Read the [protocol](protocol.md), check [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) and use a fresh Python 3.14 environment. The first three commands use only the standard library. The optional Tuldok replay scores archived test predictions. Check the definition with `python -m tuldok_project check project --json`.

```sh
python -m unittest
python score.py receipts
python score.py receipts --final-test
python -m pip install -r requirements.txt
python ../vision-transfer/prepare.py runs/parts
python train.py runs/parts runs/smoke --seed 7 --smoke
for s in 7 19; do
  python train.py runs/parts "runs/fit-$s" --seed "$s" || exit 1
done
cp runs/parts/cases.json runs/
python evaluate.py runs/parts runs/base-validation
for s in 7 19; do
  python evaluate.py runs/parts "runs/$s-validation" --run "runs/fit-$s" || exit 1
done
python score.py runs
```

Freeze the decision before continuing. The [validation records](receipts/) at `a75c855` contain the training metadata and adapter digests. The visual tower stayed fixed. Twelve query and value matrices received adapters. Every label before the assistant answer and after its stop was masked. The CUDA runs used cached snapshots, `HF_HUB_OFFLINE=1`, `--offline` and a queue around each training or generation command. The hybrid decoder used the PyTorch fallbacks for causal convolution and gated delta updates.

```sh
python evaluate.py runs/parts runs/base-test --final-test
for s in 7 19; do
  python evaluate.py runs/parts "runs/$s-test" --run "runs/fit-$s" --final-test || exit 1
done
python score.py runs --final-test
```

## Read one bad report

Both adapters got every validation report right with pictures. Test gave 71 and 69 complete matches in 72 views. Both called intact view `87897eda8f1f6d9f-1` chipped. Open that file next to view 0. The bright rim ends abruptly while the washer itself remains round. The errors tell us which case to inspect. They do not identify a cause. Seed 19 also passed two scratched washers. Both fits failed the zero false alarm rule.

The untouched model wrapped its paired test responses in Markdown. A strict consumer rejected all 72. This measures the whole interface. It cannot establish that every visual judgment was wrong. Inspect the raw text before changing the scorer on new data.

Swapping condition groups yielded no complete matches to the original targets. The same outputs followed the replacement pictures 71 and 69 times. Without an image the first fit always reported a scratch and the second always passed the washer. Each guess was right 24 times. Require an image and route missing inputs to a person. A classifier plus a fixed action table already covers this closed task.
