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

from aggregate import DATA, ROOT, aggregate, load_models, trusted_results
from papers import trusted


def build(output: Path) -> dict:
    results = trusted_results(DATA / "observations.jsonl", DATA / "papers.json")
    distributions, _ = aggregate(results, *load_models(ROOT / "models.json"))
    papers = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))
    today = datetime.date.today()
    used = {
        paper
        for models in distributions.values()
        for m in models.values()
        for x in m["metrics"].values()
        for paper in x["reports"]
    } | {model["paper"] for models in distributions.values() for model in models.values() if model["paper"]}
    benchmarks = {}
    for path in sorted((ROOT / "benchmarks").glob("*.md")):
        key = path.stem
        if key == "_global":
            continue
        meta = yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])
        if key not in distributions and not meta.get("external_only"):
            continue
        seen = {metric for model in distributions.get(key, {}).values() for metric in model["metrics"]}
        declared = ["overall", *(meta.get("suites") or []), *(meta.get("tasks") or [])]
        benchmarks[key] = {
            "name": meta["display_name"],
            "paper": meta.get("paper_url"),
            "official": meta.get("official_leaderboard"),  # kept by the benchmark's authors: a URL, or {name: URL}
            "paperswithcode": meta.get("paperswithcode"),  # per-paper results, kept by Hugging Face
            "external": bool(meta.get("external_only")),  # we link out instead of collecting rows
            "range": meta["metric"]["range"],
            "metrics": [m for m in dict.fromkeys(declared) if m in seen] + sorted(seen - set(declared)),
        }
    data = {
        "generated": today.isoformat(),
        "papers_read": sum(result["status"] == "ok" for result in results),
        "papers_trusted": sum(trusted(i, paper, today) for i, paper in papers.items()),
        "benchmarks": dict(sorted(benchmarks.items(), key=lambda kv: str(kv[1]["name"]).lower())),
        "models": distributions,
        "papers": {
            i: {k: papers[i][k] for k in ("title", "venue", "date", "citations")} if i in papers else {"title": None}
            for i in sorted(used)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    for path in (ROOT / "site").iterdir():
        shutil.copy(path, output / path.name)
    (output / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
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
