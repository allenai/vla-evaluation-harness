# VLA benchmark consensus

**Site: https://allenai.github.io/vla-evaluation-harness/leaderboard/**

A single paper's score is a claim nobody can check from the outside. This board shows, for each model and
benchmark, every score that trusted papers print for it: the value most of them agree on (usually one
measurement copied from paper to paper), how many papers measured something else, and the model's own paper.
It does not rank single-paper claims; [Papers with Code](https://paperswithcode.co/task/robotics) does that.

Scores come from the papers' tables. vla-eval did not re-run them; its own runs are in
[docs/benchmarks.md](../docs/benchmarks.md).

## Pipeline

| Step | Script | Model? |
|---|---|---|
| Papers citing each benchmark, with venue and citation count (Semantic Scholar) | `scripts/papers.py` → `data/papers.json` | no |
| Trust gate: peer-reviewed venue, or ≥ 2 citations a month since arXiv | `papers.trusted` | no |
| arXiv HTML → tables as cell grids | `scripts/tables.py` | no |
| Which cells hold which method's scores | `scripts/extract.py` → `data/observations.jsonl` | **one call per paper** |
| Read the numbers from those cells and check them | `extract.verify` | no |
| Same model across papers; median, copies, other values | `scripts/aggregate.py`, `models.json` | no |
| Static site | `scripts/build.py`, `site/` | no |

The model only points at `[row, column]` cells; the code reads the numbers, so a score cannot be invented.
A row counts when it is a method's headline result under the benchmark's standard protocol
(`benchmarks/<key>.md`); ablations and rows the paper says use another setup are stored but not counted.

## Updating

```bash
cd leaderboard/scripts
uv run papers.py          # refresh the paper list and citation counts
uv run extract.py         # extract trusted papers not yet in observations.jsonl (needs the codex CLI)
uv run build.py           # build ../_site; open ../_site/index.html through a local server
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for corrections.
