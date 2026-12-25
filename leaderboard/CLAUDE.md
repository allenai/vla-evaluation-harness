# leaderboard/

This directory is a **standalone static site**. It is NOT vla-eval output.

- `data/observations.jsonl` holds scores **read from published papers' tables** by `scripts/extract.py`.
  `scripts/aggregate.py` applies edits and sourced additions from `data/corrections.jsonl` and pools results per model and benchmark.
- vla-eval's own runs go to `results/` or user paths and are documented in `docs/benchmarks.md`.

Do not conflate the two.
