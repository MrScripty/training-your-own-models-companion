# Training Your Own Models Companion

Run the experiments that accompany [Training Your Own Models](https://github.com/bc-ai-ecosystem/training-your-own-models). Each project starts with a Python command. Tuldok adds a way to track the same work. Pumas Library is optional for projects that use pretrained weights.

## Try the first comparison

From the repository root, use Python 3.12 or later. This example uses only the standard library and needs no model downloads, GPU or database.

```sh
cd projects/model-selection
python3 -m unittest
python3 compare.py runs/first
```

Open `runs/first/comparison.json`. Which customer did both methods get wrong? See [the walkthrough](projects/model-selection/README.md) for the answer and the optional Tuldok check.

## Experimental Workshop

[Follow six investigations](workshops/README.md) from the first guess to a test on fresh cases. Predict each result, inspect a miss and decide what you would change. Start with `python3 workshops/walk.py vision --pause`.

## Project index

| Project | Available now |
|---|---|
| [Model selection](projects/model-selection/) | Five CPU methods, paired run evidence, tests and Tuldok baseline definitions |
| [Language adaptation](projects/language-adaptation/) | Three instruction families, fourteen evaluation panels per split and retention checks |
| [Vision transfer](projects/vision-transfer/) | Matched frozen and tuned backbones on paired washer images |
| [Multimodal training](projects/multimodal-training/) | Two adapter seeds with paired, absent and swapped pictures |
| [Retrieval](projects/retrieval/) | Seven CPU rankings by query type and an exact code guard |
| [Efficiency benchmarks](projects/efficiency-benchmarks/) | Qwen profiles, charged distillation costs and an optional Pumas serving check |
| [Image generation](projects/image-generation/) | Two pinned recipes, shuffled sheet and individual reviewer marks |

Finish with the [independent project](docs/independent-project.md). Build the portable router, send it twenty new messages and record your release decision in a copy of the [worksheet](docs/decision-worksheet.md).

Each project has its own dependencies, optional Tuldok definitions and saved cases. Start with the CPU replay commands in its README. Training a model is a separate choice. Use a fresh destination for each experiment and keep the original receipts intact. The machine used for the recorded fits had a shared 24 GB laptop GPU. Times include local conditions. The [experiment guide](docs/experiments.md) explains how to report another machine.

The [published book](https://bc-ai-ecosystem.github.io/training-your-own-models/) includes the chapters and offline download. The [book expansion plan](https://github.com/bc-ai-ecosystem/training-your-own-models/blob/main/plans/modern-models/plan.md) maps these projects to the comparison chapters. Existing edition 2 examples remain in the [book repository](https://github.com/bc-ai-ecosystem/training-your-own-models/tree/main/companion).

Read the [experiment guide](docs/experiments.md) before adding a comparison. The [Apache 2.0 license](LICENSE) covers this repository's original materials. Check separate terms before downloading or sharing external weights and data.
