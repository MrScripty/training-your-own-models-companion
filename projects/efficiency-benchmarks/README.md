# Which method fits the budget?

**Planned experiment.** Compare full updates, LoRA and QLoRA on one base. Evaluate distillation separately with teacher cost included.

Proposed files include `measure.py`, `summarize.py`, `profiles/`. Add tests and an optional Tuldok project under `project/` once the Python commands work.

Record quality, actual updates, peak allocated memory, elapsed time and warm inference latency. Separate training and inference measurements.

Follow the [experiment guide](../../docs/experiments.md).
