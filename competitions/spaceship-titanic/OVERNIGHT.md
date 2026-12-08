# Overnight instructions

Canonical guide: **[`NEXT_STEPS.md`](NEXT_STEPS.md)**.

Quick facts:

- Best LB: **0.80570** (`submissions/submission_v2.csv`, OOF 0.81905)
- Agent mid-run kills (`exit 4294967295`) came from **parallel train jobs + ~5 GB free RAM**, not bad imports
- Local overnight: one process → `python -u -m src.train_light` (see `NEXT_STEPS.md`)
