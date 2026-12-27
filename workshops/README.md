# Experimental Workshop

Choose one question. Write down a prediction and the result that would make you change course. The walkthrough pauses before revealing each validation result. When you can defend a choice, compare it with [the lock](selection.json) and open the final comparison.

From this folder with Python 3.12 or later, no packages or weights needed.

```sh
python3 -m unittest
python3 walk.py vision --pause
python3 walk.py vision --round 3
python3 walk.py vision --final-test
```

| Name | First question | Validation rounds | Locked rounds |
|---|---|---:|---|
| vision | Did changing weights ruin the washer classifier? | 9 | 1, 4 |
| language | Can a work order adapter learn returns without forgetting? | 11 | 1, 4 |
| inspection | Does a second picture have to agree? | 10 | 1, 4, 9 |
| routing | Can a desk suggestion earn its place after a failed release check? | 12 | 1, 12 |
| search | Which kind of request needs a word match? | 9 | 1, 8, 9 |
| distill | Did the student benefit from the teacher or the extra labels? | 11 | 1, 10, 11 |

Read [the rules](protocol.md) first. The hypotheses in `recipes` include wrong guesses. The early shorthand “frozen head” means a trained head on a frozen backbone throughout. Each round has a numbered JSON record with its settings, software, gold answers and predictions. Look up a displayed case ID in that record. In `notes` each line after the opening bracket gives the observation and decision for one validation round. Adjacent rounds can test different branches of an idea. They need not improve in order. A seed of zero denotes one deterministic ranking or routing run. The two identical neighbor-only rows use one shared gallery.

The prompts, questions, sketches of customer requests and generated sensor readings are original examples under the repository's Apache 2.0 license. The original projects supply the renderer, model revisions, training messages and catalog. Check their terms before downloading any weights. No fitted weights are distributed. The data and choices were developed by the same author. New cases from the same generator are a modest check. A new customer, camera or catalog is another experiment.

## Repeat the fits

Use a clean copy of this repository including `projects`. Run from `workshops`. The recorded machine used Linux, Python 3.14.7 and a shared RTX 5090 Laptop GPU. Use CUDA 13.4 torch wheels for that setup. CPU studies hide CUDA. Keep your environment separate.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
python trial.py routing 1 runs
python walk.py routing --root runs --round 1
python suggest.py "Can a courier apply for work here?"
```

Routing needs only the [classical packages](../projects/model-selection/requirements.txt) plus their dependencies. Its rule-only rounds fit the classifier for diagnostics and ignore its vote. The standalone suggestion needs only Python. Distillation uses torch on CPU. Search builds both indexes for every comparison using [MiniLM and the original articles](../projects/retrieval/README.md). Times include setup. They are unsuitable for comparing service costs.

Vision loads the [MobileNet weights](../projects/vision-transfer/README.md). Only language and inspection need fitted parents. Make those once, skipping parents you already have. Use the exact layouts below. The training commands use the [work order](../projects/language-adaptation/README.md) and [report](../projects/multimodal-training/README.md) protocols. Inspection also loads the frozen DINOv2 gallery encoder. On a shared machine put the local GPU queue command before every GPU Python invocation. Once all models are cached you can set `HF_HUB_OFFLINE=1`.

```sh
(
  set -e
  cd ../projects/language-adaptation
  for s in 7 19; do python train.py qwen "runs/qwen-$s" --seed "$s"; done
)
(
  set -e
  cd ../projects/multimodal-training
  python ../vision-transfer/prepare.py runs/parts
  for s in 7 19; do python train.py runs/parts "runs/fit-$s" --seed "$s"; done
)
```

Here is a full CPU cycle. Substitute the study name and final validation number in the table to repeat another. Always start at round 1 and choose an unused output root. Run all validations before the separate test loop. Inspect scores and predictions between trials. Keep the checkpoints and camera records together. The second loop only accepts frozen rounds and checks that fitted states match. For routing and search it reconstructs the deterministic model or index. Other studies load saved weights or their measured outputs. Inspection caches full camera readings once per split and adds the degraded stream on demand.

```sh
set -e
for n in $(seq 1 11); do python trial.py distill "$n" repeat; done
python walk.py distill --root repeat
# Stop and record your decision before opening the final panel.
for n in 1 10 11; do python trial.py distill "$n" repeat --final-test; done
python walk.py distill --root repeat --final-test
```

To explore a new idea, work in a disposable branch. Append a hypothesis and settings to a recipe before running its new validation number. Read the score from `trial.py`. The sealed walkthrough refuses changed plans. Keep your own log, create a fresh panel and write a new lock for a new study. Reusing the revealed test as a score to beat converts it into development data.

## Optional Tuldok replay

With [Tuldok at 1b3d8952](https://github.com/MrScripty/Tuldok/tree/1b3d8952) importable, check the definitions. A managed build requires a configured private installation as described in [the first project](../projects/model-selection/README.md). Set CPU to a Python 3.12 executable. Review code before running it.

```sh
python -m tuldok_project check project --json
python -m tuldok_project build project steps/vision-03 --connect cpu="$CPU"
python -m tuldok_project build project --all --connect cpu="$CPU"
python -m tuldok_project plan project --all --json
```

Each step runs the same offline walkthrough for one decision and writes `decision.json`. Building all also reveals final comparisons. The [managed record](managed.json) lists all run IDs, file hashes and the unchanged plan. All 68 outputs matched standalone replay. The managed jobs grade existing results. Use the Python training commands to change the predictions. Regenerate definitions with `python definitions.py` after changing a study. The unit test compares every declared source list to the generator.

## Repeatability

All 62 validation rounds ran again from a clean checkout at `079a744`, including both pairs of parent fits. The [comparison](replication.json) contains digests for each seed and round. Each search decision is the entire ordered shortlist. For a complete rerun in a single output root, use `python replicate.py runs`. For one study add `--study vision` or another name.

The newly trained inspection adapters had different weights. Across two seeds and ten policies, 29 of 960 decisions changed. These decisions share parts and camera readings. We repeated the same locked inspection comparison with those adapters, without tuning again. The native control was sensitive to the new fit. The selected rescan still passed both seeds. We have not isolated why the weights differed. The same test panel supplies no extra independent cases.

```sh
python replicate.py repeat --study inspection
python walk.py inspection --root repeat --final-test
```

The [second set of readings](repeat/inspection) preserves those differences separately. All other studies reproduced the full validation predictions. Their original locked test predictions remain the only scored confirmation. All commands used cached model files and existing environments.
