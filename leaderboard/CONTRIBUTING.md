# Contributing to the leaderboard

Edit the source of the data you want to change.

| Problem | Fix |
|---|---|
| Two names for one model show up as two rows, or one name mixes two models | `models.json`: `names` holds the normalized labels (`aggregate.normalize`) that belong to a model key; `paper` is the model's own arXiv id |
| A row is counted or left out wrongly, or sits under the wrong benchmark | Add a line to `data/corrections.jsonl`: `{"paper", "table", "label" (or "*"), optional "benchmark", "set": {"variant"/"deviation"/"label"/"benchmark"/"drop"}, "why"}`. It is applied at build time and survives re-extraction |
| A paper's numbers are wrong or missing | Re-extract it with `uv run scripts/extract.py <arxiv id>`; if many papers fail the same way, fix the benchmark's protocol text instead |
| A verified result is missing after extraction and aggregation | Add it to `data/manual.jsonl` with a direct source and a protocol note |
| A benchmark's standard protocol or score keys are wrong | `benchmarks/<key>.md` (frontmatter: keys and aggregation; `**Standard**` line: what the model is told) |
| A paper is missing | It must cite the benchmark and meet the inclusion criteria in `scripts/papers.py`; run `papers.py`, then `extract.py` |

Do not edit numbers in `data/observations.jsonl` by hand: they are read from the papers' tables and a
re-extraction overwrites them. To add a benchmark, add `benchmarks/<key>.md` with its arXiv `paper_url`.

## Reviewed results

Check the paper cites the benchmark and follows its standard protocol. Use a versioned source with
explicit values or an official episode log pinned to a commit. Never estimate scores from bar heights.
Record one JSON line per source with `paper`, `benchmark`, `source` (HTTPS), `note`, `by`, and
`results` mapping model keys from `models.json` to metric values in board units. Keep distinct
policies and reasoning modes separate. Exclude ablations.

Use the most detailed available scores. A reported `overall` without all parts requires
`allow_reviewed_overall: true` in the benchmark definition and a check of the averaging protocol.
Manual results fill gaps per paper, model and metric. Extracted scores take precedence.
Run `papers.py` to refresh eligibility for new sources, then `build.py` to check the row details.

Run `uv run --group leaderboard pytest leaderboard/tests` before opening a PR.
