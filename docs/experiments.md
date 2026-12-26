# Publishing a comparison

1. Start in one project directory. Document the question, the cheapest baseline, a primary metric, guardrails and what would change the decision.
2. Record the data source, terms, revision and checksum. Generate a split manifest that keeps related records together. Test for shared groups and duplicate case IDs. Pass the finished assignments through Tuldok unchanged.
3. Provide a Python command, exact package versions and a small CPU check. Track every local helper in the Tuldok step. Keep downloads, checkpoints and raw run folders out of Git.
4. Tune on validation data. Record attempted settings, seeds by purpose, effective batch sizes and actual update counts. Freeze the candidate, baseline and scoring rule before opening a fresh test split.
5. Save predictions keyed by case ID. Reject comparisons with missing or extra cases. Recompute metrics from predictions and inspect disagreements. Include a failure case and limits on interpretation.
6. For a managed run, compare outputs with the Python path. Document any numerical tolerance before testing. A successful project check alone establishes file validity.
7. Publish reviewed, redistributable evidence under the project's `receipts/` directory. Include the command, code revision, model and data revisions, split digest, environment, time, memory when measured, scores and limits. Exclude credentials, private records and local paths.

For a book release, pin a tested companion commit or tag. The book owns its curated receipts and figures. Cite the originating run and verify its numbers before importing a result. Never build the book against a moving branch.
