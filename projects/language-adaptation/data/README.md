# Work order data

All messages, names, jobs and probe questions are invented for this repository and covered by its license. No real users or private records are involved. The four messages in `probes.json` are development fixtures. The separate [job list](../configs/split.json) assigns 18 jobs to training, six to validation and six to test. Never pass the case ID or job index to a model.

Each job has eight notes. Four contain corrected totals, two are blocked, and each of four plan types occurs twice. An unconfirmed intention or an open question becomes “not agreed”. Dated and undated agreements carry the exact action. The structured fields and the final text are generated together. Test jobs use familiar templates and the same small pool of actions, names and blockers. Results measure transfer to new job titles within these templates. They tell us little about spontaneous prose.

The split manifest stores the digest of each ordered JSON row list serialized with Python's default separators and sorted keys. Template checks record ID digests and maximum lengths. Rendering validates boundaries without predicting test answers. Opening test metrics is a separate step.
