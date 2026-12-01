# leaderboard/

This directory is a **standalone static site**. It is NOT vla-eval output.

- `data/observations.jsonl` holds scores **read from published papers' tables** by `scripts/extract.py`.
  `scripts/aggregate.py` pools them per model and benchmark; nothing here comes from running `vla-eval`.
- vla-eval's own runs go to `results/` or user paths and are documented in `docs/benchmarks.md`.

Do not conflate the two.
