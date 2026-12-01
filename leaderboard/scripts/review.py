# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
#
# [tool.ty.rules]
# unresolved-import = "ignore"
# ///
"""List what a reviewer (a stronger model or a person) should look at, largest effect first.

    uv run review.py            # prints the queue; fixes go to data/corrections.jsonl or models.json

The extractor is good at pointing at cells and unreliable at judgments, so each check below watches a
judgment: is the row a variant, does it use another protocol, which model is it.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from itertools import combinations

from aggregate import DATA, ROOT, aggregate, load_models, normalize, trusted_results


def main() -> None:
    results = trusted_results(DATA / "observations.jsonl", DATA / "papers.json")
    names, models = load_models(ROOT / "models.json")
    distributions, _ = aggregate(json.loads(json.dumps(results)), names, models)

    print("## Share of rows left out, per benchmark (a high share usually means the protocol text misleads)")
    kept, total = Counter(), Counter()
    for result in results:
        for o in result["observations"]:
            total[o["benchmark"]] += 1
            kept[o["benchmark"]] += not (o["variant"] or o["deviation"])
    for benchmark, n in total.most_common():
        print(f"  {benchmark:13s} {n - kept[benchmark]:5d} of {n:5d} left out ({1 - kept[benchmark] / n:.0%})")

    print("\n## Tables where every row is marked as another protocol (one decision fixes the whole table)")
    tables = defaultdict(list)
    for result in results:
        for o in result["observations"]:
            if not o["variant"]:
                tables[result["paper"], o["table"], o["benchmark"]].append(o["deviation"])
    flagged = [(len(v), k, Counter(v).most_common(1)[0][0]) for k, v in tables.items() if all(v)]
    for n, (paper, table, benchmark), reason in sorted(flagged, reverse=True)[:40]:
        print(f"  {n:3d} rows  {paper} {table:12s} {benchmark:12s} {reason}")
    print(f"  ... {len(flagged)} tables, {sum(n for n, _, _ in flagged)} rows in total")

    print("\n## Names used by 3+ papers that models.json does not know (register, or merge with a known model)")
    unknown = Counter()
    for result in results:
        seen = {normalize(o["label"]) for o in result["observations"] if not (o["variant"] or o["deviation"])}
        unknown.update(name for name in seen if name and name not in names)
    for name, n in unknown.most_common(40):
        if n >= 3:
            print(f"  {n:3d} papers  {name}")

    print("\n## Two names, same scores on every shared metric (one model under two labels? merge in models.json)")
    twins = []
    for benchmark, entries in distributions.items():
        seen = defaultdict(set)  # (metric, value) -> models; 0 and 100 say nothing
        for key, model in entries.items():
            for metric, summary in model["metrics"].items():
                for value in set(summary["reports"].values()):
                    if 0.5 < value < 99.5 or (summary["max"] <= 5 and value > 0):
                        seen[metric, value].add(key)
        shared = Counter(
            pair for keys in seen.values() if 2 <= len(keys) <= 6 for pair in combinations(sorted(keys), 2)
        )
        for (a, b), n in shared.items():
            if n >= 3 and n == min(len(entries[a]["metrics"]), len(entries[b]["metrics"])):
                twins.append((n, benchmark, entries[a]["name"], entries[b]["name"]))
    for n, benchmark, a, b in sorted(twins, reverse=True)[:60]:
        print(f"  {benchmark:12s} {n:2d} metrics  {a[:34]:34s} ~ {b[:34]}")
    print(f"  ... {len(twins)} in total")

    print("\n## Reports far from what other papers print for the same model (wrong column, unit or model?)")
    far = []
    for benchmark, entries in distributions.items():
        for key, model in entries.items():
            for metric, summary in model["metrics"].items():
                values = list(summary["reports"].values())
                if len(values) < 5:
                    continue
                spread = statistics.pstdev(values) or 1e-9
                for paper, value in summary["reports"].items():
                    if abs(value - summary["median"]) > max(4 * spread, 15):
                        far.append(
                            (
                                abs(value - summary["median"]),
                                benchmark,
                                model["name"],
                                metric,
                                paper,
                                value,
                                summary["median"],
                            )
                        )
    for _, benchmark, name, metric, paper, value, median in sorted(far, reverse=True)[:40]:
        print(f"  {benchmark:12s} {name[:24]:24s} {metric:16s} {paper}: {value} (median {median})")
    print(f"  ... {len(far)} in total")

    print("\n## Widely reported models whose own paper has no counted row")
    missing = []
    for benchmark, entries in distributions.items():
        for model in entries.values():
            best = max(model["metrics"].values(), key=lambda s: s["papers"])
            if best["papers"] >= 5 and best["first_party"] is None:
                missing.append((best["papers"], benchmark, model["name"], model["paper"] or "paper unknown"))
    for n, benchmark, name, paper in sorted(missing, reverse=True)[:40]:
        print(f"  {n:3d} papers  {benchmark:12s} {name[:28]:28s} {paper}")


if __name__ == "__main__":
    main()
