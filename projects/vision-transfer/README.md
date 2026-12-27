# How many labels buy a useful classifier?

A scratch should follow the washer across views. Try making the decision with a linear head on fixed features first. Read the [protocol](protocol.md) and check the terms for [MobileNet](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html), [DINOv2](https://huggingface.co/facebook/dinov2-small) and [ViT](https://huggingface.co/google/vit-base-patch16-224) before downloading the [pinned weights](configs/study.json). Images are original generated fixtures under the repository license.

## Replay or refit

From this directory use a fresh Python 3.14 environment. The first four commands after installation need no GPU or pretrained weights.

```sh
python -m pip install -r requirements.txt
python -m unittest
python summarize.py receipts
python summarize.py receipts --final-test
python prepare.py runs/parts
python fit.py runs/parts mobile runs/smoke
```

Open `runs/parts/crops.png`. Read top to bottom as intact, chipped, scratched. Check all four columns for accidental clipping of the rim. The optional Tuldok definition in `project/` renders the manifest and this crop sheet. Check it with `python -m tuldok_project check project --json`. Its file outputs are for inspection. For training, keep the directory of PNGs produced by the Python command.

Run the complete comparison with a CUDA build of PyTorch. Keep the saved checkpoints until the second loop finishes. Use fresh output directories. The recorded run used the GPU queue for each command.

```sh
for m in mobile dino vit; do
  python fit.py runs/parts "$m" "runs/$m-validation" --device cuda --study || exit 1
done
python summarize.py runs
# Freeze the comparison before opening test.
for m in mobile dino vit; do
  python evaluate.py runs/parts "runs/$m-validation" "runs/$m-test" --device cuda || exit 1
done
python summarize.py runs --final-test
```

## Where the decision changed

The [receipts](receipts/) preserve per-view probabilities and training records from the scripts at `de1c051`. Test used the same weight digests as validation at `929bb0a`. Seconds and peak allocated MiB describe fitting on a shared GPU. The two seeds reuse the same evaluation objects.

Only ViT at four objects per class passed the validation rule. Its mean F1 rose from 0.916 to 1.000. On test the gap shrank to 0.965 versus 0.993. That falls short of the promised five points. Keep the frozen head. Frozen DINOv2 at this budget got both views right on all test objects. Real lighting, new defects and a different renderer remain untested.

At 32 objects per class, tuned MobileNet missed all 48 defective views per seed. Tuned DINOv2 missed none yet averaged only 0.351 F1. Calling a scratch a chip still costs F1. Inspect the class predictions before interpreting a low miss count. Low learning rates, short training and batch statistics deserve separate experiments. This comparison changed the whole update policy at once.
