# Contributing to the leaderboard

Edit the source of the data you want to change. For corrections, set `by` to the reviewer’s
model ID (e.g. `gpt-6.3-astra` or `claude-opus-5-5`) or a human reviewer’s `@handle`.

| Problem | Fix |
|---|---|
| Two names for one model show up as two rows, or one name mixes two models | `models.json`: `names` holds the normalized labels (`aggregate.normalize`) that belong to a model key; `paper` is the model's own arXiv id |
| A row is counted or left out wrongly, or sits under the wrong benchmark | Add a line to `data/corrections.jsonl`: `{"paper", "table", "label" (or "*"), optional "benchmark", "set": {"variant"/"deviation"/"label"/"benchmark"/"drop"}, "why"}`. It is applied at build time and survives re-extraction |
| A paper's numbers are wrong or missing | Re-extract it with `uv run scripts/extract.py <arxiv id>`; if many papers fail the same way, fix the benchmark's protocol text instead |
| A verified result is missing after extraction and aggregation | Use `set.use_reported_overall` or `add` in `data/corrections.jsonl` as described below |
| A benchmark's standard protocol or score keys are wrong | `benchmarks/<key>.md` (frontmatter: keys and aggregation; `**Standard**` line: what the model is told) |
| A paper is missing | It must cite the benchmark and meet the inclusion criteria in `scripts/papers.py`; run `papers.py`, then `extract.py` |

Do not edit numbers in `data/observations.jsonl` by hand: they are read from the papers' tables and a
re-extraction overwrites them. To add a benchmark, add `benchmarks/<key>.md` with its arXiv `paper_url`.

## Reviewed results

Check the paper cites the benchmark and follows its standard protocol. Use a versioned source with
explicit values or an official episode log pinned to a commit. Never estimate scores from bar heights.
Use one line per model in `data/corrections.jsonl` with `paper`, `benchmark`, `source` (HTTPS),
`why`, and `by`. Keep distinct policies and reasoning modes separate. Exclude ablations.

- For an extracted overall, select the row by `table` and `label` and use
  `"set": {"use_reported_overall": true}`. When labels repeat, include the zero-based
  `overall_cell` from the extraction, e.g. `[18, 9]`. The score follows the selected cell on re-extraction.
- For a missing observation, use `"add": {"label": "...", "overall": ...}` or supply named
  sub-scores in board units alongside `label`. Reuse a model identified by an eligible extracted
  row on any benchmark. Register the model in `models.json` if it appears only in manual additions.

Both operations fill gaps per paper, model and metric after aggregation. Computed means take precedence.
Use a reported overall only when it follows the benchmark's scoring rules. If the weighting differs,
retain the compatible sub-scores so the board can recompute the mean.
Run `papers.py` to refresh eligibility for new sources, then `build.py` to check the row details.

Run `uv run --group leaderboard pytest leaderboard/tests` before opening a PR.
