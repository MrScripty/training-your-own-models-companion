# When does a learned index beat keyword search?

**Planned experiment.** Compare lexical search, MiniLM, BGE, Qwen3-Embedding and reciprocal rank fusion.

Proposed files include `index.py`, `rank.py`, `evaluate.py`. Add tests and an optional Tuldok project under `project/` once the Python commands work.

Freeze the corpus and relevance labels. Report recall at five by query type, index size and query latency. Include unknown codes.

Follow the [experiment guide](../../docs/experiments.md).
