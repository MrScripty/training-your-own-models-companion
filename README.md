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

## Project index

| Project | Available now |
|---|---|
| [Model selection](projects/model-selection/) | Five CPU methods, paired run evidence, tests and Tuldok baseline definitions |
| [Language adaptation](projects/language-adaptation/) | Three-tokenizer audit, tests and Tuldok step |
| [Vision transfer](projects/vision-transfer/) | Experiment brief |
| [Multimodal training](projects/multimodal-training/) | Experiment brief |
| [Retrieval](projects/retrieval/) | Experiment brief |
| [Efficiency benchmarks](projects/efficiency-benchmarks/) | Experiment brief |
| [Image generation](projects/image-generation/) | Experiment brief |

The [book expansion plan](https://github.com/bc-ai-ecosystem/training-your-own-models/blob/expansion/modern-models/plans/modern-models/plan.md) maps these projects to proposed lessons. Existing edition 2 examples remain in the [book repository](https://github.com/bc-ai-ecosystem/training-your-own-models/tree/edition-2/companion).

Read the [experiment guide](docs/experiments.md) before adding a comparison. The [Apache 2.0 license](LICENSE) covers this repository's original materials. Check separate terms before downloading or sharing external weights and data.
