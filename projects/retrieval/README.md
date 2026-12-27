# When does a learned index beat keyword search?

Start with the [fixed protocol](protocol.md) and [24 original articles](data/articles.tsv). The last column contains a question. Hide it from every index. These invented articles teach retrieval and carry the repository license. They are unsuitable as repair instructions. See the [pinned revisions](configs/models.json) and read the terms for [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) and [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) before downloading weights.

Use a new Python 3.14 environment and run from this directory.

```sh
python -m pip install -r requirements.txt
python -m unittest
python evaluate.py receipts
for m in lexical mini bge qwen; do
  python rank.py "$m" "runs/$m" || exit 1
done
python evaluate.py runs --out runs/scores.json
```

Only the ranking loop needs the models. Use fresh output paths and add `--offline` if the pinned snapshots are cached. We used offline FP32 CPU inference with three threads. Each dense run also times the fused search independently. MiniLM averages unpadded tokens. BGE takes the first token and Qwen takes the last real token. See `index.py` for the query instructions and normalization. Run `python -m tuldok_project check project --json` to check the optional CPU replay definition. It scores the archived rankings without the models.

## Which searches survived?

Counts in the top five out of 24, from the [rankings](receipts/). The final two columns give array bytes and median warm milliseconds per query on this shared CPU.

| Search | Code | Named | Plain | Bytes | ms |
|---|---:|---:|---:|---:|---:|
| Word TF-IDF | 24 | 17 | 3 | 3892 | 0.37 |
| MiniLM | 23 | 24 | 23 | 36864 | 4.27 |
| BGE | 24 | 22 | 19 | 36864 | 10.31 |
| Qwen | 24 | 24 | 23 | 98304 | 181.21 |
| MiniLM + words | 24 | 24 | 18 | 40756 | 5.02 |
| BGE + words | 24 | 23 | 15 | 40756 | 10.37 |
| Qwen + words | 24 | 24 | 17 | 102196 | 183.07 |

MiniLM and Qwen clear all three floors. Try MiniLM with direct code lookup first if showing five suggestions. For plain A11 MiniLM placed the backlit camera sixth. It put only 16 plain answers first. Show suggestions to a person. These results do not justify automatically applying a remedy. Fusion rescued the code miss while losing five net hits on plain requests. Common words count even when they add little meaning.

The separate guard recognized all 24 code queries and requested clarification on all 12 absent or ambiguous examples. This says nothing about typos or mixed requests. No random seeds, training or validation search were involved. Each article supplied its own questions. Test on independent writers before relying on the choice.
