# A desk suggestion that can decline

Start with the [blank worksheet](decision-worksheet.md). Here is a worked decision. Staff would like a proposed destination for a single request. Nobody gets moved automatically. Reviewing everything by hand costs no model mistakes and saves no reading. Our candidate is the CPU word model retained in the [router study](../projects/model-selection/). A held-out result from that comparison is no longer a fresh release test.

## Before looking

Reuse the original grouped training and validation splits. The source and twenty new messages in `data/new-desk.tsv` are invented here under the repository license. Each new row represents a separate customer. The author knew the task. This small challenge is a demonstration, with no claim to represent real demand. A request outside the four desks or asking two desks for help belongs in review.

Keep the app under 100 KiB excluding Python. It must work offline on a CPU with no third-party packages at inference time. Make a suggestion only for known vocabulary and a top score of at least 0.60. This threshold is a rule of thumb. Require suggestions for at least one third of all messages and at least 80% correct among suggestions. Require zero suggestions on review-only cases. A single violation keeps manual triage in place. Never treat a high softmax score as proof that a message is in scope.

## Build and inspect

In `projects/model-selection`, install `requirements.txt` in a new Python 3.14 environment. The exporter rebuilds the grouped split and fits TF-IDF and logistic regression on the training portion. It writes a ZIP application with code, terms in column order, IDF, coefficients, intercepts, a threshold and ordered labels. The runner lowercases, extracts words of two or more characters, weights counts, normalizes each vector and applies the learned scores. No pickle or weight download is required.

```sh
python export_router.py runs/desk
python -I runs/desk/router.pyz "Please send the invoice."
python -I runs/desk/router.pyz "zzz"
```

Compare the validation output in `runs/desk/package.json` to the [saved package record](../projects/model-selection/receipts/desk/package.json). The exporter checks every probability against the earlier validation run within 0.00000001. All 24 messages matched. Twelve received suggestions and ten were correct. These validation messages are all in scope. They cannot test the last guardrail.

Freeze the application and the three decision rules before reading the new messages. This second command checks the archive hash, launches the actual application once per case with isolated Python, verifies each response and writes a separate receipt. Keep the new file beside the package.

```sh
python export_router.py runs/desk --new-desk
```

## Keep the desk manual

The [new desk replay](../projects/model-selection/receipts/desk/new-desk.json) used the package frozen at `d17d825`. The archive occupied 9,749 bytes on the recorded build. Ten suggestions for twenty inputs met coverage. Nine correct suggestions among ten met selective accuracy. One review-only case got a suggestion, which failed the last requirement.

Read n20. “Can I speak to someone about a job?” received delivery with a top score near 0.714. Familiar words can outweigh the absence of the right desk. The current fallback catches unknown vocabulary and lower scores, and misses some confident errors. Keep every request with a person. An out-of-scope detector would need new training examples, fresh customers and its own rejection check. Do not raise the threshold just past the observed mistake and call that a tested fix.

The app is a local exercise. It reads a command argument and prints one result. Use synthetic inputs. The shell may retain command history. If you rebuild with a different Python or compression library, compare outputs and record the new archive hash before use.
