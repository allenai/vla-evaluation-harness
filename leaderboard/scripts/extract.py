# /// script
# requires-python = ">=3.11"
# dependencies = ["beautifulsoup4>=4.12", "lxml>=5", "pyyaml>=6"]
#
# [tool.ty.rules]
# unresolved-import = "ignore"
# ///
"""Turn one paper's benchmark tables into verified observations.

The model reads the whole paper but only points at table cells; every number
is read from the parsed table, so it cannot invent a score.

    uv run extract.py 2502.19645
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from aggregate import derive, score_keys
from papers import PAPERS, trusted
from tables import Table, fetch, number, paper_text, parse

ROOT = Path(__file__).resolve().parents[1]
OBSERVATIONS = ROOT / "data" / "observations.jsonl"
MODEL = "gpt-6.1-terra"  # gpt-6-luna returned nothing for half of the papers at this input length

# How papers usually label a score key or state the protocol; shown to the model next to the keys.
HINTS = {
    "libero": "libero_10 is the 10-task long-horizon suite, usually labelled 'Long' or 'LIBERO-Long'; "
    "libero_90 is a separate 90-task suite and is rare. 50 demos per task is 500 per suite: that is standard. "
    "Training on the OpenVLA-style cleaned demonstrations (failed or no-op episodes removed) is also standard.",
    "calvin": "N_tasks is the success rate of completing N tasks in a row (columns 1..5); "
    "the overall score is 'Avg. Len.' (0-5).",
    "simpler_env": "there is no overall score; never set overall_cell.",
    "vlabench": "keys are <track>_<metric>: track is in_dist (In-dist./In Distribution), cross_category "
    "(Category), commonsense (Common Sense), semantic_instruction (Instruction) or unseen_texture (Texture); "
    "metric is PS (progress score), SR (success rate) or IS (intention score). A column averaged over all five "
    "tracks is avg_<metric>. If a table names no metric, read the paper to decide; if it stays unclear, skip it.",
    "libero_pro": "keys are <suite>_<perturbation>: suite is goal, spatial, long (LIBERO-10) or object; "
    "perturbation is ori (unperturbed), obj (object appearance), pos (object positions/layout/swap), "
    "sem (reworded instruction), task (a different task) or env (environment/scene). 'Position swap on "
    "LIBERO-Goal' is goal_pos. A column averaged over all four suites for one perturbation is "
    "mean_<perturbation>; an average over fewer suites gets no key. Never key a suite-level average.",
}

_CELL = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}
_RECORD = {
    "table": {"type": "string"},
    "benchmark": {"type": "string"},
    "method_cell": _CELL,
    "own_method": {"type": "boolean"},
    "variant": {"type": "boolean"},
    "deviation": {"type": "string"},
    "scores": {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["key", "cell"],
            "properties": {"key": {"type": "string"}, "cell": _CELL},
        },
    },
    "overall_cell": {**_CELL, "type": ["array", "null"]},
}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["records"],
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list(_RECORD),
                "properties": _RECORD,
            },
        }
    },
}

PROMPT = """\
You are indexing the benchmark results of one robotics paper. Two documents follow; do not use tools.

- benchmarks.md: the benchmarks we track, their score keys and their standard protocol.
- paper.txt: the full paper. Every table appears as a block `[TABLE <id>] ... [END TABLE <id>]` whose rows
  are `r<row>: [c<col>] cell | [c<col>] cell ...`.

For every table row that reports a method's score on a tracked benchmark, return one record that points at
table cells. Never write a score yourself. Cover baselines as well as the paper's own methods, and appendix
and ablation tables as well as main tables.

- table: the table id.
- benchmark: a key from benchmarks.md. Ignore real-robot results and benchmarks that are not listed.
- method_cell: [row, col] of the cell holding the method's name.
- own_method: true if the method is this paper's proposal or built on it; false for baselines from other work.
- variant: true if the row is an ablation, hyperparameter sweep or component study rather than a method's
  headline result. A named baseline or the paper's final model is not a variant.
- deviation: "" unless the paper explicitly says the reported cells were measured differently from the
  benchmark's standard protocol (other split, fewer demonstrations, extra perturbation, different metric ...);
  then say how in at most 12 words. Do not guess: a protocol the paper does not describe is "".
  Reporting only some suites, tasks or perturbations is not a deviation: point at the cells that are there.
  Neither is the number of evaluation episodes, chains, seeds or runs. If the paper's overall is weighted differently
  from the benchmark's definition, keep the sub-scores and leave overall_cell null.
- scores: one entry per reported sub-score, keyed with that benchmark's score keys, each with its [row, col].
  Skip empty or "-" cells.
- overall_cell: [row, col] of the benchmark's overall score as defined in benchmarks.md, or null.

A method listed under several settings gets one record per setting. If nothing applies, return no records.
"""


def benchmarks() -> dict[str, dict]:
    """Frontmatter of every locally ranked benchmark."""
    out = {}
    for path in sorted((ROOT / "benchmarks").glob("*.md")):
        if path.stem == "_global":
            continue
        meta = yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])
        if not meta.get("external_only"):
            out[path.stem] = meta
    return out


def aggregation_keys(meta: dict) -> list[str]:
    aggregation = meta.get("aggregation")
    return aggregation.get("keys") or [] if isinstance(aggregation, dict) else []


def definitions(metas: dict[str, dict]) -> str:
    out = []
    for key, meta in metas.items():
        body = (ROOT / "benchmarks" / f"{key}.md").read_text(encoding="utf-8").split("---", 2)[2]
        standard = re.search(r"\*\*Standard\*\*:?(.*?)(?:\n## |\Z)", body, re.S)
        keys = list(dict.fromkeys([*(meta.get("suites") or []), *(meta.get("tasks") or []), *aggregation_keys(meta)]))
        out.append(
            f"### {key} ({meta['display_name']}; overall range {meta['metric']['range']})\n"
            f"score keys: {', '.join(keys) or '(none; use overall_cell only)'}\n"
            f"standard protocol: {' '.join(standard.group(1).split()) if standard else 'see paper'}"
            + (f"\nhints: {HINTS[key]}" if key in HINTS else "")
        )
    return "\n\n".join(out)


def ask(prompt: str, model: str = MODEL, effort: str = "low", timeout: int = 1200) -> tuple[dict, dict]:
    """One structured answer from `codex exec`; returns (answer, usage)."""
    with tempfile.TemporaryDirectory() as tmp:
        schema, out = Path(tmp, "schema.json"), Path(tmp, "out.json")
        schema.write_text(json.dumps(SCHEMA), encoding="utf-8")
        command = ["codex", "exec", "-m", model, "-c", f"model_reasoning_effort={effort}", "-s", "read-only"]
        command += [
            "--skip-git-repo-check",
            "--ephemeral",
            "--json",
            "--output-schema",
            str(schema),
            "-o",
            str(out),
            "-",
        ]
        started = time.time()
        run = subprocess.run(command, input=prompt, capture_output=True, encoding="utf-8", timeout=timeout, cwd=tmp)
        usage = {"seconds": round(time.time() - started, 1)}
        for line in run.stdout.splitlines():
            if '"usage"' in line:
                usage.update(json.loads(line).get("usage") or {})
        if run.returncode or not out.exists():
            raise RuntimeError(f"codex failed: {run.stderr[-400:] or run.stdout[-400:]}")
        return json.loads(out.read_text(encoding="utf-8")), usage


def verify(record: dict, table: Table, meta: dict) -> tuple[dict | None, str]:
    """Read the pointed cells; return (observation, "") or (None, reason)."""
    rows, cols = len(table.grid), len(table.grid[0])

    def cell(rc):
        r, c = rc
        return table.grid[r][c] if 0 <= r < rows and 0 <= c < cols else None

    label = cell(record["method_cell"])
    if not label or re.fullmatch(r"[\d.\s±%]+", label):
        return None, "method cell is empty or numeric"
    lo, hi = meta["metric"]["range"]
    label_row, label_col = record["method_cell"]
    values, cells, percent = {}, {}, False
    pointers = [item for item in record["scores"] if item["key"] in score_keys(meta)]  # drop keys we do not track
    if record["overall_cell"]:
        pointers.append({"key": "overall", "cell": record["overall_cell"]})
    for item in pointers:
        text = cell(item["cell"])
        value = number(text) if text else None
        if value is None:
            return None, f"{item['key']}: cell {item['cell']} is not a number ({text!r})"
        if not lo <= value <= (hi if item["key"] == "overall" else max(hi, 100)):  # sub-scores may be rates in %
            return None, f"{item['key']}: {value} outside the metric range"
        r, c = item["cell"]
        # a wide table continued in a second block repeats the method label on the score's row or column
        if (
            r != label_row
            and c != label_col
            and label not in table.grid[r]
            and label not in [g[c] for g in table.grid]
        ):
            return None, f"{item['key']}: cell {item['cell']} is not on the method's row or column"
        values[item["key"]] = value
        cells[item["key"]] = item["cell"]
        percent = percent or "%" in text
    if not values:
        return None, "no scores"
    overall = values.pop("overall", None)
    keys = aggregation_keys(meta)
    parts = derive(values, meta)
    mean = sum(parts[k] for k in keys) / len(keys) if keys and all(k in parts for k in keys) else None
    if mean is None and overall is not None and keys and len(values) == len(keys):
        if abs(sum(values.values()) / len(values) - overall) <= 0.3:
            return None, f"overall is the mean of {sorted(values)}, which are not the aggregation keys"
    return {
        "benchmark": record["benchmark"],
        "table": table.id,
        "label": label,
        "cells": {"method": record["method_cell"], **cells},  # where each value was read, for audits
        "cites": table.cites.get(f"{label_row},{label_col}", []),
        "own_method": record["own_method"],
        "variant": record["variant"],
        "deviation": record["deviation"],
        "scores": values,
        "percent": percent,  # a pointed cell carries "%", so a value like 0.5 is not a fraction
        "overall": overall,  # as printed in the paper; may be weighted differently from `mean`
        "mean": mean,  # the benchmark's own aggregate, when every part is reported
    }, ""


def extract(arxiv_id: str, model: str = MODEL, effort: str = "low") -> dict:
    """One model call per paper."""
    result = {"paper": arxiv_id, "status": "ok", "observations": [], "rejected": [], "references": {}, "usage": {}}
    path = fetch(arxiv_id)
    if path is None:
        return result | {"status": "no_html"}
    html = path.read_text(encoding="utf-8", errors="replace")
    parsed, bibliography = parse(html)
    tables = {table.id: table for table in parsed}
    metas = benchmarks()
    prompt = f"{PROMPT}\n=== benchmarks.md ===\n{definitions(metas)}\n\n=== paper.txt ===\n{paper_text(html)}"
    try:
        answer, result["usage"] = ask(prompt, model, effort)
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return result | {"status": f"error: {e}"[:300]}
    for record in answer["records"]:
        meta, table = metas.get(record["benchmark"]), tables.get(record["table"])
        if meta is None or table is None:
            result["rejected"].append({"record": record, "reason": "unknown benchmark or table"})
            continue
        observation, reason = verify(record, table, meta)
        if observation:
            result["observations"].append(observation)
        else:
            result["rejected"].append({"record": record, "reason": reason})
    cited = {ref for o in result["observations"] for ref in o["cites"]}
    result["references"] = {ref: bibliography.get(ref, "") for ref in sorted(cited)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arxiv_ids", nargs="*", help="papers to (re)extract; default: trusted papers not yet done")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="stop after this many papers")
    args = parser.parse_args()
    done = (
        {r["paper"]: r for r in map(json.loads, OBSERVATIONS.read_text(encoding="utf-8").splitlines())}
        if OBSERVATIONS.exists()
        else {}
    )
    ids = args.arxiv_ids
    if not ids:
        today = datetime.date.today()
        papers = json.loads(PAPERS.read_text(encoding="utf-8"))
        ids = [i for i, paper in papers.items() if i not in done and trusted(i, paper, today)]
    cache = ROOT / ".cache" / "observations"
    cache.mkdir(parents=True, exist_ok=True)

    def one(arxiv_id: str) -> dict | None:
        path = cache / f"{arxiv_id}.json"  # survives an interrupted batch
        if path.exists() and arxiv_id not in args.arxiv_ids:
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            result = extract(arxiv_id, args.model, args.effort)
        except Exception as e:  # keep the batch going; the paper is retried on the next run
            print(arxiv_id, f"failed: {e!r}"[:200], flush=True)
            return None
        print(arxiv_id, result["status"], len(result["observations"]), len(result["rejected"]), flush=True)
        if result["status"] not in ("ok", "no_html"):
            return None
        record = {k: result[k] for k in ("paper", "status", "observations", "references")}
        record["rejected"] = len(result["rejected"])
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return record

    ids = ids[: args.limit]
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(one, ids))
    done.update({record["paper"]: record for record in records if record})
    lines = [json.dumps(done[k], ensure_ascii=False, separators=(",", ":")) for k in sorted(done)]
    OBSERVATIONS.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    if failed := [arxiv_id for arxiv_id, record in zip(ids, records) if record is None]:
        raise SystemExit(f"{len(failed)} of {len(ids)} papers failed: {' '.join(failed[:20])}")


if __name__ == "__main__":
    main()
