# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
#
# [tool.ty.rules]
# unresolved-import = "ignore"
# ///
"""Group observations by model and benchmark and summarise what the papers report.

uv run aggregate.py            # data/observations.jsonl -> data/distributions.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

_DROP = [
    r"\[[^\]]*\]",  # numeric citations: "[ 23 ]"
    r"\((?:[^()]*\b(?:19|20)\d\d[a-z]?[^()]*)\)",  # author-year citations: "( Kim et al., 2024 )"
    r"\((?:ours?|fine-?tuned|ft|scratch|reproduced?|reported|official|baseline|pre-?trained|zero-?shot)\)",
    r"[†‡*§¶✓]",
    r"\b(?:ours?)\b",
    r"\b[A-Z][\w'-]+ et al\.?.*$",  # bare author citations: "X-VLA Zheng et al."
]


def normalize(label: str) -> str:
    """A method label reduced to the name papers share: 'π_0 (fine-tuned) [ 3 ]' -> 'pi0'."""
    text = unicodedata.normalize("NFKC", label)
    for pattern in _DROP:
        text = re.sub(pattern, " ", text, flags=0 if "A-Z" in pattern else re.I)
    text = text.lower().replace("π", "pi").replace("_", "")
    return re.sub(r"[\s\-–—]+", "", text).strip("()+:,. ")


def load_models(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """models.json -> (normalized name -> model key, model key -> {name, paper})."""
    models = json.loads(path.read_text()) if path.exists() else {}
    return {name: key for key, model in models.items() for name in model["names"]}, models


def percent_scale(observations: list[dict], metas: dict) -> None:
    """Rescale tables that print success rates as fractions (0.765) to percent, in place."""
    by_table = defaultdict(list)
    for o in observations:
        by_table[o["table"], o["benchmark"]].append(o)
    for (_, benchmark), group in by_table.items():
        numbers = [v for o in group for v in [*o["scores"].values(), o["overall"], o["mean"]] if v is not None]
        if metas[benchmark]["metric"]["range"][1] != 100 or len(numbers) < 3 or max(numbers) > 1:
            continue
        for o in group:
            o["scores"] = {k: v * 100 for k, v in o["scores"].items()}
            o["overall"], o["mean"] = (None if v is None else v * 100 for v in (o["overall"], o["mean"]))


def overall(observation: dict, meta: dict) -> float | None:
    """The benchmark's aggregate: our mean of its parts when defined, else the printed overall."""
    if isinstance(meta.get("aggregation"), dict):
        return observation["mean"]
    return None if meta.get("aggregation") == "forbidden" else observation["overall"]


def summarise(reports: dict[str, float], own_paper: str | None) -> dict:
    """reports: paper -> score. `common` is the value most papers print, usually copied from one source."""
    scores = sorted(reports.values())
    common, count = Counter(round(s, 1) for s in scores).most_common(1)[0]
    return {
        "median": round(statistics.median(scores), 2),
        "min": round(scores[0], 2),
        "max": round(scores[-1], 2),
        "papers": len(scores),
        "common": common,
        "common_papers": count,
        "first_party": round(reports[own_paper], 2) if own_paper in reports else None,
        "reports": {paper: round(score, 2) for paper, score in sorted(reports.items())},
    }


def aggregate(results: list[dict], names: dict[str, str], models: dict[str, dict]) -> tuple[dict, Counter]:
    own_papers = {key: model.get("paper") for key, model in models.items()}
    metas = {
        p.stem: yaml.safe_load(p.read_text().split("---", 2)[1])
        for p in (ROOT / "benchmarks").glob("*.md")
        if p.stem != "_global"
    }
    cells: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    labels: dict[str, Counter] = defaultdict(Counter)
    claimed: dict[str, set[str]] = defaultdict(set)  # model -> papers presenting it as their own method
    stats: Counter = Counter()
    by_paper_model = Counter(paper for paper in own_papers.values() if paper)
    sole_model = {paper: key for key, paper in own_papers.items() if paper and by_paper_model[paper] == 1}
    for result in results:
        percent_scale(result["observations"], metas)
        for o in result["observations"]:
            stats["observations"] += 1
            name = normalize(o["label"])
            if o["variant"] or o["deviation"] or not name:
                stats["skipped (variant, other protocol or unnamed)"] += 1
                continue
            model = names.get(name, name)
            if model == name and o["own_method"] and result["paper"] in sole_model:
                model = sole_model[result["paper"]]  # the paper's own headline row, under a label we do not know
            labels[model][re.sub(r"\s*[\[(].*$", "", o["label"]).strip() or o["label"]] += 1
            if o["own_method"]:
                claimed[model].add(result["paper"])
            metrics = dict(o["scores"])
            if (score := overall(o, metas[o["benchmark"]])) is not None:
                metrics["overall"] = score
            for metric, score in metrics.items():
                cells[model, o["benchmark"], metric][result["paper"]].append(score)
            stats["used"] += 1
    out: dict = defaultdict(dict)
    for (model, benchmark, metric), by_paper in sorted(cells.items()):
        # the model's own paper is the one models.json names, else the only paper that presents it as its own
        own = own_papers.get(model) or (next(iter(claimed[model])) if len(claimed[model]) == 1 else None)
        entry = out[benchmark].setdefault(
            model,
            {
                "name": models[model]["name"] if model in models else labels[model].most_common(1)[0][0],
                "paper": own,
                "metrics": {},
            },
        )
        # a paper listing the model under several settings counts once, at its best row
        entry["metrics"][metric] = summarise({paper: max(scores) for paper, scores in by_paper.items()}, own)
    return out, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=Path, default=DATA / "observations.jsonl")
    parser.add_argument("-o", "--output", type=Path, default=DATA / "distributions.json")
    args = parser.parse_args()
    results = [json.loads(line) for line in args.observations.read_text().splitlines()]
    distributions, stats = aggregate(results, *load_models(ROOT / "models.json"))
    args.output.write_text(json.dumps(distributions, ensure_ascii=False, separators=(",", ":")))
    print(dict(stats))
    for benchmark, models in distributions.items():
        multi = sum(1 for m in models.values() if max(x["papers"] for x in m["metrics"].values()) >= 2)
        print(f"{benchmark:13s} models {len(models):5d}  reported by 2+ papers {multi}")


if __name__ == "__main__":
    main()
