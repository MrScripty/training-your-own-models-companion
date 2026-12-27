# Does the sidecar preserve an embedding?

We checked the [Pumas Library v0.9.1 Torch sidecar](https://github.com/MrScripty/Pumas-Library/tree/7f3720049237920478267afbae144fa582a7d096/torch-server) on Linux, separately from the desktop app. This is a private development route. The [loader](https://github.com/MrScripty/Pumas-Library/blob/7f3720049237920478267afbae144fa582a7d096/torch-server/loaders/text_encoder_loader.py) supports safetensors text embeddings and defaults to mean pooling and normalization when declarations are omitted. That is the recipe we want for the [retrieval project's MiniLM](../retrieval/configs/models.json). A model needing a different pooling rule deserves its own check.

Use a fresh Python 3.14 environment. Set PUMAS to a clean checkout of the exact commit above. Check the repository identity before running its code. The helper checks four source hashes and runs a private CPU process bound to a fresh loopback port. It assigns a one-use token, restricts the model root, loads only the pinned model and shuts down its own process. No existing service or configuration is used.

```sh
python -m pip install -r requirements-serve.txt
python serve_check.py "$PUMAS/torch-server" runs/served.json
```

Use a fresh output file. The recorded runs added `--offline` with a complete MiniLM snapshot. The first attempt failed before loading because the cache lacked `1_Pooling/config.json`. Fetch the complete pinned files before taking the machine offline.

The direct path masks padding, averages the final hidden states and divides by the vector length. The served path uses `/api/load` then `/api/text/embeddings`. Require three rows in order, 384 finite numbers each and maximum absolute error no larger than 0.00001. Compare every coordinate before reporting success. Both runs gave [identical vectors](receipts/served.json). The first shutdown warned about a Python semaphore. The replay with an interrupt sent to our own child exited cleanly with byte-identical results.

A desktop import, public gateway, GPU kernel, longer input, exported classifier and generation with an adapter are all outside this check. Keep the direct path for unsupported operations.
