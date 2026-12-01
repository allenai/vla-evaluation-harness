# Contributing to the leaderboard

Everything on the site is computed from three committed files; fix the one that is wrong.

| Problem | Fix |
|---|---|
| Two names for one model show up as two rows, or one name mixes two models | `models.json`: `names` holds the normalized labels (`aggregate.normalize`) that belong to a model key; `paper` is the model's own arXiv id |
| A paper's row is wrong, missing, or should not count | Re-extract it with `uv run scripts/extract.py <arxiv id>`; if the result is still wrong, the benchmark's protocol text needs to be clearer |
| A benchmark's standard protocol or score keys are wrong | `benchmarks/<key>.md` (frontmatter: keys and aggregation; `**Standard**` line: what the model is told) |
| A paper is missing | It must cite the benchmark and meet the inclusion criteria in `scripts/papers.py`; run `papers.py`, then `extract.py` |

Do not edit numbers in `data/observations.jsonl` by hand: they are read from the papers' tables and a
re-extraction overwrites them. To add a benchmark, add `benchmarks/<key>.md` with its arXiv `paper_url`.

Run `uv run --group leaderboard pytest leaderboard/tests` before opening a PR.
