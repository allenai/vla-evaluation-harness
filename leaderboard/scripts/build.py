# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
#
# [tool.ty.rules]
# unresolved-import = "ignore"
# ///
"""Assemble the static site: site/ plus one data.json computed from the committed observations.

uv run build.py -o _site/leaderboard
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
from pathlib import Path

import yaml

from aggregate import DATA, ROOT, aggregate, load_models


def build(output: Path) -> dict:
    results = [json.loads(line) for line in (DATA / "observations.jsonl").read_text().splitlines()]
    distributions, _ = aggregate(results, *load_models(ROOT / "models.json"))
    papers = json.loads((DATA / "papers.json").read_text())
    used = {
        paper
        for models in distributions.values()
        for m in models.values()
        for x in m["metrics"].values()
        for paper in x["reports"]
    }
    benchmarks = {}
    for key in distributions:
        meta = yaml.safe_load((ROOT / "benchmarks" / f"{key}.md").read_text().split("---", 2)[1])
        seen = {metric for model in distributions[key].values() for metric in model["metrics"]}
        declared = ["overall", *(meta.get("suites") or []), *(meta.get("tasks") or [])]
        benchmarks[key] = {
            "name": meta["display_name"],
            "paper": meta.get("paper_url"),
            "unit": meta["metric"].get("unit", ""),
            "range": meta["metric"]["range"],
            "metrics": [m for m in dict.fromkeys(declared) if m in seen] + sorted(seen - set(declared)),
        }
    data = {
        "generated": datetime.date.today().isoformat(),
        "papers_read": len(results),
        "benchmarks": dict(sorted(benchmarks.items(), key=lambda kv: str(kv[1]["name"]).lower())),
        "models": distributions,
        "papers": {
            i: {k: papers[i][k] for k in ("title", "venue", "date")} if i in papers else {"title": None}
            for i in sorted(used)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    for path in (ROOT / "site").iterdir():
        shutil.copy(path, output / path.name)
    (output / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    data = build(args.output)
    cells = sum(len(models) for models in data["models"].values())
    print(
        f"{args.output}: {len(data['benchmarks'])} benchmarks, {cells} model entries, {data['papers_read']} papers read"
    )


if __name__ == "__main__":
    main()
