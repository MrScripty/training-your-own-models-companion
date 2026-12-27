# What changes when the generator changes?

Read the [protocol](protocol.md) and [prompts](prompts.jsonl). Inspect the [numbered sheet](receipts/blind.jpg) before reading the [individual judgments](receipts/scores.csv). Use `python evaluate.py receipts` and `python -m unittest` to check the arithmetic without model downloads. The optional CPU step in `project/` repeats this tally. Verify the definition with `python -m tuldok_project check project --json`.

## Repeat the panel

Read the terms for [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md), [TAESD](https://huggingface.co/madebyollin/taesd/tree/614f76814bbe30edbe2e627ace1c2234c81a2c0e) and [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6). All three are [pinned](configs/study.json). The repository license covers our scripts and prompts. The numbered sheet contains model outputs. Model weights are excluded.

Use a fresh Python 3.14 environment with CUDA and allow room for the Z snapshot alone to occupy about 33 GB. Set BOOK to the unpacked book download containing `examples/`. The original [card generator](https://github.com/MrScripty/training-your-own-models/blob/72a223e43504bdf00625a855fdf52abbb7c018c5/companion/examples/diffusion/make_image_cards.py) has SHA-256 `d6c082e723c04c504df3123f4a7afb6d55b35b7a8d98f548eecd3a98d69d962a`.

```sh
python -m pip install -r requirements.txt
python "$BOOK/examples/diffusion/make_image_cards.py" --out runs/reference
python sample.py sd runs/sd
python sample.py z runs/z
python evaluate.py runs --cards runs/reference/train --out runs/review
```

Use fresh destinations. The recorded GPU runs used a queue and `--offline` with cached snapshots. The local Z files matched the pinned upstream blobs. To score a new run, open `runs/review/blind.jpg` and fill in both binary marks for every row of `runs/review/scores.csv` before checking the key. Then run the following.

```sh
cp -r runs/sd runs/z runs/review/
python evaluate.py runs/review
```

## What I could see

The [unmarked panel](receipts/blind.jpg) and empty scores were frozen at `ad67b14`. One AI reviewer scored the shuffled sheet. The styles make the recipes easy to tell apart even with the names hidden. Count 03 differently if you accept the partly hidden square. That changes one score and leaves the decision alone.

| Recipe | Content / 12 | Presentation / 12 | Both / 12 | Warm median seconds | Variation | Closest card gap |
|---|---:|---:|---:|---:|---:|---:|
| SD + tiny decoder | 4 | 0 | 0 | 0.107 | 0.253 | 0.230 |
| Z with offload | 11 | 12 | 11 | 13.969 | 0.128 | 0.146 |

The bigger recipe clears this narrow quality rule at a high latency cost. The faster recipe often painted texture or produced extra objects. We changed decoder, denoiser, prompt encoder, precision, scheduler and offload together. The timing difference belongs to the recipes on this shared laptop. No one factor explains it. No reference gap triggered the local copying flag. The larger variation for SD includes failures. Variation alone rewards pictures that miss the assignment.

The chapter's adapter trainer targets SD attention modules and a particular noise objective. We did not transplant it or any adapter weights to Z. The panel asks whether training a new adapter is even necessary for these four requests.
