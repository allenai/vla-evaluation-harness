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
import datetime
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from papers import read_corrections, trusted

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

_DROP = [
    r"\[[^\]]*\]|\(\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\)",  # numeric citations: "[ 23 ]", "( 22 )"
    r"\((?:[^()]*\b(?:19|20)\d\d[a-z]?[^()]*)\)",  # author-year citations: "( Kim et al., 2024 )"
    r"\((?:ours?|fine-?tuned|ft|scratch|reproduced?|reported|official|baseline|pre-?trained|zero-?shot)\)",
    # venue tags some tables append to baselines: "GR-1 ( ICLR'24 )", "UniVLA (RSS)", "NORA (ArXiv)"
    r"\(\s*(?:arxiv|corr|iclr|icml|neurips|neruips|nips|corl|rss|cvpr|iccv|eccv|icra|iros|ra-?l|aaai|t-?ro|ijrr|tmlr|tpami)\b[^()]*\)",
    r"footnotemark:?",
    r"[†‡*∗⋆★§¶✓⋄]|\^(?=[\s†‡*∗⋆★§¶✓⋄]*$)",  # footnote marks; a trailing "^" is one, "10^-3" is not
    r"\b(?:ours?)\b",
    r"\b[A-Z][\w'-]+ (?:et al\.?|and others|Contributors)\b.*$",  # bare author citations: "X-VLA Zheng et al."
]


def normalize(label: str) -> str:
    """A method label reduced to the name papers share: 'π_0 (fine-tuned) [ 3 ]' -> 'pi0'."""
    text = unicodedata.normalize("NFKC", label)
    for pattern in _DROP:
        text = re.sub(pattern, " ", text, flags=0 if "A-Z" in pattern else re.I)
    text = text.lower().replace("π", "pi").replace("_", "")
    return re.sub(r"[\s\-–—]+", "", text).replace("(", "").replace(")", "").strip(":,. ")


def load_models(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """models.json -> (normalized name -> model key, model key -> {name, paper})."""
    models = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {name: key for key, model in models.items() for name in model["names"]}, models


def percent_scale(observations: list[dict], metas: dict) -> None:
    """Rescale tables that print success rates as fractions (0.765) to percent, in place.

    Sub-scores are always rates; the overall is one only when the benchmark's metric tops out at 100.
    """
    by_table = defaultdict(list)
    for o in observations:
        by_table[o["table"], o["benchmark"]].append(o)
    for (_, benchmark), group in by_table.items():
        rates = [v for o in group for v in o["scores"].values()]
        totals = [v for o in group for v in (o["overall"], o["mean"]) if v is not None]
        overall_is_rate = metas[benchmark]["metric"]["range"][1] == 100
        if overall_is_rate:
            rates, totals = rates + totals, rates + totals
        if any(o.get("percent") for o in group):
            continue  # the cells say "%": the numbers are already percentages, however small
        for o in group:
            if _fractions(rates):
                o["scores"] = {k: v * 100 for k, v in o["scores"].items()}
            if overall_is_rate and _fractions(totals):
                o["overall"] = None if o["overall"] is None else o["overall"] * 100


def _fractions(values: list[float]) -> bool:
    """Heuristic: a table whose rates all sit in [0, 1]. Two near-zero percentages alone are not enough."""
    return bool(values) and max(values) <= 1 and (len(values) >= 3 or min(values) >= 0.05)


# Labels that name a role in one paper's table, not a model the next paper could mean too.
_GENERIC = re.compile(r"(baseline|base|vanilla|default|full(model)?|original|none|w/o?.*|[+].*|variant.*|ablation.*)")
# Labels that describe a setting of some method rather than name one: "DP (w/o act. pretraining)", "N=90".
_SETTING = re.compile(
    r"w/o|without|\bonly\b|=|\bno[ -]|ablat|^[^a-z]*$|^.{0,2}$|^\(\w\)$"
    r"|^\W*(?:full|base(?:line)?)\b|^\W*ours?\b(?!\s*\(\s*[A-Za-z][A-Za-z+]+\s*\)\W*$)",  # "Ours (LaDA)" names one
    re.I,
)


def score_keys(meta: dict) -> set[str]:
    aggregation = meta.get("aggregation")
    declared = [*(meta.get("suites") or []), *(meta.get("tasks") or [])]
    if not isinstance(aggregation, dict):
        return set(declared)
    return {*declared, *(aggregation.get("keys") or []), *(aggregation.get("means") or {})}


def derive(scores: dict[str, float], meta: dict) -> dict[str, float]:
    """Add the means a benchmark defines over other keys (`aggregation.means`); computed beats printed."""
    aggregation = meta.get("aggregation")
    out = dict(scores)
    for key, parts in (aggregation.get("means") or {} if isinstance(aggregation, dict) else {}).items():
        if all(part in out for part in parts):  # in order, so a mean may build on earlier ones
            out[key] = sum(out[part] for part in parts) / len(parts)
    return out


def overall(observation: dict, meta: dict) -> float | None:
    """The benchmark's aggregate: the mean of its parts when it defines one, else the printed overall."""
    aggregation = meta.get("aggregation")
    if isinstance(aggregation, dict):
        scores = derive(observation["scores"], meta)
        keys = aggregation.get("keys") or []
        return sum(scores[key] for key in keys) / len(keys) if keys and all(key in scores for key in keys) else None
    return None if aggregation == "forbidden" else observation["overall"]


def summarise(reports: dict[str, float], own_paper: str | None, digits: int) -> dict:
    """reports: paper -> score. `common` is the value most papers print, usually copied from one source.

    Papers round the same number differently (63.18 vs 63.2), so copies are matched at `digits` decimals;
    each paper's own value is kept in `reports`.
    """
    reports = {paper: round(score, 2) for paper, score in sorted(reports.items())}
    scores = sorted(reports.values())
    common, count = Counter(round(score, digits) for score in scores).most_common(1)[0]
    return {
        "median": round(statistics.median(scores), 2),
        "min": scores[0],
        "max": scores[-1],
        "papers": len(scores),
        "common": common,
        "common_papers": count,
        "same": [paper for paper, score in reports.items() if count > 1 and round(score, digits) == common],
        "first_party": reports.get(own_paper) if own_paper else None,
        "reports": reports,
    }


def reviewed_scores(scores: dict, meta: dict) -> dict:
    """Manual inputs use board units. Compute all available means before accepting a verified overall."""
    allowed = score_keys(meta)
    if meta.get("aggregation") != "forbidden":
        allowed.add("overall")
    if meta.get("external_only") or not scores or scores.keys() - allowed:
        raise ValueError(f"Invalid reviewed scores: {scores}")
    lo, hi = meta["metric"]["range"]
    for value in scores.values():
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"Invalid reviewed score: {value}")
    metrics = derive(scores, meta)
    computed = overall({"scores": metrics, "overall": None}, meta)
    if computed is not None:
        metrics["overall"] = computed
    return metrics


def aggregate(results: list[dict], names: dict[str, str], models: dict[str, dict]) -> tuple[dict, Counter]:
    own_papers = {key: model.get("paper") for key, model in models.items()}
    metas = {
        p.stem: yaml.safe_load(p.read_text(encoding="utf-8").split("---", 2)[1])
        for p in (ROOT / "benchmarks").glob("*.md")
        if p.stem != "_global"
    }
    cells: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    settings: dict[tuple[str, str, str, str], dict[str, set[float]]] = defaultdict(lambda: defaultdict(set))
    reviewed: list[tuple[str, dict, dict]] = []
    labels: dict[str, Counter] = defaultdict(Counter)
    claimed: dict[str, set[str]] = defaultdict(set)  # model -> papers presenting it as their own method
    stats: Counter = Counter()
    by_paper_model = Counter(paper for paper in own_papers.values() if paper)
    sole_model = {paper: key for key, paper in own_papers.items() if paper and by_paper_model[paper] == 1}
    for result in results:
        for fix in result.get("additions", []):
            scores = fix["add"].copy()
            name = normalize(scores.pop("label"))
            reviewed.append((names.get(name, name), scores, fix))
        # Scaling replaces scores and overall. Keep the extracted values for review and repeat builds.
        observations = [o.copy() for o in result["observations"]]
        percent_scale(observations, metas)
        for o in observations:
            stats["observations"] += 1
            name = normalize(o["label"])
            model = names.get(name, name)
            if not name and o["own_method"] and result["paper"] in sole_model:
                model = sole_model[
                    result["paper"]
                ]  # a bare "Ours"; "Ours (7B)" may be another size, so it is dropped below
            if o["variant"] or o["deviation"] or not model:
                stats["skipped (variant, other protocol or unnamed)"] += 1
                continue
            unnamed = _GENERIC.fullmatch(model) or _SETTING.search(o["label"]) or not (o["cites"] or o["own_method"])
            if model not in models and unnamed:
                stats["skipped (label does not identify a model)"] += 1
                continue
            shown = re.sub(r"\(\s*ours?\s*\)|^\W*ours?\s*\(\s*([^()]+?)\s*\)", r"\1", o["label"], flags=re.I)
            for i in (0, 1, 3, 4, 7):  # the label without its citation, venue tag or footnote marks
                shown = re.sub(_DROP[i], "", shown, flags=0 if "A-Z" in _DROP[i] else re.I)
            shown = re.sub(r"[†‡*∗⋆★§¶⋄]|\^(?=\W*$)", "", shown)
            labels[model][" ".join(shown.split()) or o["label"]] += 1
            if o["own_method"]:
                claimed[model].add(result["paper"])
            meta = metas[o["benchmark"]]
            metrics = {key: score for key, score in derive(o["scores"], meta).items() if key in score_keys(meta)}
            if (score := overall(o, meta)) is not None:
                metrics["overall"] = score
            elif "overall_source" in o:
                reviewed.append((model, {"overall": o["overall"]}, o["overall_source"]))
            for metric, score in metrics.items():
                settings[model, o["benchmark"], result["paper"], o["label"]][metric].add(score)
            stats["used"] += 1
    # Replace printed means within each setting before combining labels from the same paper.
    for (model, benchmark, paper, _), scores in settings.items():
        _pool_tables(scores, metas[benchmark])
        for metric, values in scores.items():
            cells[model, benchmark, metric][paper].extend(values)
    # Fill gaps only. Re-extraction may already supply a score for this model and paper.
    sources: dict[tuple[str, str, str], dict] = defaultdict(dict)
    for model, scores, fix in reviewed:
        paper, benchmark = fix["paper"], fix["benchmark"]
        if model not in labels and model not in models:
            raise ValueError(f"Unregistered model: {model}")
        for metric, value in reviewed_scores(scores, metas[benchmark]).items():
            key = model, benchmark, metric
            if paper in sources[key]:
                raise ValueError(f"Duplicate reviewed score for {paper}: {key}")
            if paper not in cells[key]:
                cells[key][paper].append(value)
                sources[key][paper] = {"url": fix["source"], "note": fix["why"]}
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
        digits = 2 if metric == "overall" and metas[benchmark]["metric"]["range"][1] <= 10 else 1
        best = {paper: max(scores) for paper, scores in by_paper.items()}
        entry["metrics"][metric] = summarise(best, own, digits)
        if source := sources.get((model, benchmark, metric)):
            entry["metrics"][metric]["sources"] = source
    return out, stats


def _pool_tables(scores: dict[str, set[float]], meta: dict) -> None:
    """Compute means across tables for one paper and label, using only unambiguous parts."""
    aggregation = meta.get("aggregation")
    if not isinstance(aggregation, dict) or not aggregation.get("means"):
        return
    pooled = {metric: next(iter(values)) for metric, values in scores.items() if len(values) == 1}
    for key, parts in [*aggregation["means"].items(), ("overall", aggregation.get("keys") or [])]:
        if parts and all(part in pooled for part in parts):
            pooled[key] = sum(pooled[part] for part in parts) / len(parts)
            scores[key] = {pooled[key]}  # computed beats printed


def apply_corrections(results: list[dict], path: Path) -> list[str]:
    """Apply row edits and collect sourced additions. Report selectors that no longer match."""
    by_paper = {result["paper"]: result for result in results}
    stale = []
    for fix in read_corrections(path):
        paper = fix["paper"]
        if ("add" in fix) == ("set" in fix):
            raise ValueError(f"Expected exactly one of add or set for {paper}")
        changes = fix.get("set", {})
        reported = changes.get("use_reported_overall", False)
        if ("add" in fix or reported) and not (
            fix.get("benchmark") and fix.get("source", "").startswith("https://") and fix.get("why") and fix.get("by")
        ):
            raise ValueError(f"Missing provenance for {paper}")
        if "add" in fix:
            if paper not in by_paper:
                result = {"paper": paper, "status": "manual", "observations": []}
                results.append(result)
                by_paper[paper] = result
            by_paper[paper].setdefault("additions", []).append(fix)
            continue
        if changes.keys() - {"variant", "deviation", "label", "benchmark", "drop", "use_reported_overall"}:
            raise ValueError(f"Unsupported correction for {paper}: {changes}")
        rows = [
            o
            for o in by_paper.get(paper, {}).get("observations", [])
            if o["table"] == fix["table"]
            and fix["label"] in ("*", o["label"])
            and fix.get("benchmark", o["benchmark"]) == o["benchmark"]
            and ("overall_cell" not in fix or o.get("cells", {}).get("overall") == fix["overall_cell"])
        ]
        if not rows:
            stale.append(f"{paper} {fix['table']} {fix['label']!r}")
            continue
        if reported and len(rows) != 1:
            raise ValueError(f"Ambiguous reported overall for {paper} {fix['table']} {fix['label']!r}")
        if reported and "benchmark" in changes:
            raise ValueError(f"Correct the benchmark before reviewing its overall for {paper}")
        for o in rows:
            o.update({k: v for k, v in changes.items() if k not in ("drop", "use_reported_overall")})
            if reported:
                o["overall_source"] = fix
        if changes.get("drop"):
            result = by_paper[paper]
            result["observations"] = [o for o in result["observations"] if all(o is not row for row in rows)]
    return stale


def trusted_results(observations: Path, papers: Path) -> list[dict]:
    """Combine extracted and reviewed results before applying the same paper eligibility test."""
    listed, today = json.loads(papers.read_text(encoding="utf-8")), datetime.date.today()
    results = [json.loads(line) for line in observations.read_text(encoding="utf-8").splitlines()]
    for stale in apply_corrections(results, papers.with_name("corrections.jsonl")):
        print(f"correction matches no row (paper re-extracted?): {stale}")
    return [r for r in results if r["paper"] in listed and trusted(r["paper"], listed[r["paper"]], today)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=Path, default=DATA / "observations.jsonl")
    parser.add_argument("-o", "--output", type=Path, default=DATA / "distributions.json")
    args = parser.parse_args()
    results = trusted_results(args.observations, DATA / "papers.json")
    distributions, stats = aggregate(results, *load_models(ROOT / "models.json"))
    args.output.write_text(json.dumps(distributions, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(dict(stats))
    for benchmark, models in distributions.items():
        multi = sum(1 for m in models.values() if max(x["papers"] for x in m["metrics"].values()) >= 2)
        print(f"{benchmark:13s} models {len(models):5d}  reported by 2+ papers {multi}")


if __name__ == "__main__":
    main()
