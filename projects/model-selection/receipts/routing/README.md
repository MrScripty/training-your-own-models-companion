# Customer routing run, December 26, 2026

The [fixed protocol](../../protocol.md) compares text representations with one logistic head each. Code revision `efb7986` of this repository produced the predictions. Validation was committed at `ddc6ce0` before scoring test cases. The [run commands](../../README.md) used cached checkpoints with `--offline` and the archived validation report for the final decision. The machine was a shared Intel Core Ultra 9 275HX running Linux. Each fit used three CPU threads. LFM2 used the reference PyTorch convolution path. Timings include neither downloads nor GPU work.

| Method | Validation macro F1 | Test macro F1 | Lowest test recall | Test Brier | Median ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Training prior | 0.100 | 0.100 | 0.000 | 0.750 | <0.01 | 125 |
| TF-IDF | 0.745 | 0.664 | 0.500 | 0.494 | 0.24 | 127 |
| ModernBERT | 0.790 | 0.847 | 0.750 | 0.460 | 20.32 | 1420 |
| Qwen3 | 0.665 | 0.774 | 0.500 | 0.423 | 68.62 | 4346 |
| LFM2 | 0.836 | 0.713 | 0.500 | 0.383 | 47.03 | 2903 |

LFM2 won validation. Its test gain over TF-IDF was 0.048909, below 0.05. Keep TF-IDF as the reference. ModernBERT had the highest test F1. A new comparison needs new customers. With only 16 test customers, a small gap can turn on one message. Inspect `c13-first`. A refund request mentions a bus that never arrived. All four fitted heads chose delivery.

One deterministic split, one fit per method per phase, no tuning trials. The split seed is 7341. Pretrained loading uses seed 0. No minibatch optimizer updates occur in the frozen backbones. The head solver iterations, software versions, input hashes, probabilities and timings are in each method file. See the [validation](validation/report.json) and [test](test/report.json) summaries. The top-label confidence gap is a coarse diagnostic and can hide opposite errors. A balanced synthetic sample cannot predict traffic, latency or accuracy in production.
