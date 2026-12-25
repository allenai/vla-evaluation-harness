# vla-eval leaderboard

**Site: https://allenai.github.io/vla-evaluation-harness/leaderboard/**

Papers often report different scores for the same model on the same benchmark. For each model and
benchmark, this board collects the scores reported across papers and shows the median, the most frequently
reported value, the number of papers reporting a different one, and the value in the model's own paper.

Most scores come from automatic table extraction. Reviewed additions link to their sources in the row
details. Both can contain errors. The harness's own runs are in [docs/benchmarks.md](../docs/benchmarks.md).

## Pipeline

| Step | Script | Model? |
|---|---|---|
| Papers citing each benchmark, with venue and citation count (Semantic Scholar) | `scripts/papers.py` → `data/papers.json` | no |
| Inclusion: peer-reviewed venue, or ≥ 2 citations a month since arXiv | `papers.trusted` | no |
| arXiv HTML → tables as cell grids | `scripts/tables.py` | no |
| Which cells hold which method's scores | `scripts/extract.py` → `data/observations.jsonl` | **one call per paper** |
| Read the numbers from those cells and check them | `extract.verify` | no |
| Same model across papers; median, most reported value, other values | `scripts/aggregate.py`, `models.json` | no |
| Reviewed judgments laid over the extraction | `data/corrections.jsonl` | by a stronger model or a person |
| Verified results missing from the aggregation | `data/manual.jsonl` | reviewed against the cited source |
| What to review next, largest effect first | `scripts/review.py` | no |
| Static site | `scripts/build.py`, `site/` | no |

During automatic extraction the model only points at `[row, column]` cells and the code reads the numbers from them, so every
sub-score is a value printed in the paper's table (it can still be the wrong cell). Where a benchmark
defines its overall or another score as the mean of sub-scores, the board computes that mean instead of using the
paper's, also when the paper prints the sub-scores in separate tables.
A row counts when it is a method's headline result under the benchmark's standard protocol
(`benchmarks/<key>.md`); ablations and rows the paper says use another setup are stored but not counted.

## Updating

```bash
cd leaderboard/scripts
uv run papers.py          # refresh the paper list and citation counts
uv run extract.py         # extract eligible papers not yet in observations.jsonl (needs the codex CLI)
uv run build.py           # build ../_site; open ../_site/index.html through a local server
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for corrections.
