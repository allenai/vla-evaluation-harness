# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6"]
#
# [tool.ty.rules]
# unresolved-import = "ignore"
# ///
"""List the arXiv papers that cite a tracked benchmark, with what Semantic Scholar knows about them.

uv run papers.py               # refresh data/papers.json and report how many pass the trust gate
"""

from __future__ import annotations

import datetime
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "data" / "papers.json"
API = "https://api.semanticscholar.org/graph/v1/paper/ARXIV:{id}/citations?fields={fields}&limit=1000&offset={offset}"
FIELDS = "externalIds,title,venue,citationCount,publicationDate"
MIN_CITATIONS_PER_MONTH = 2


def read_corrections(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def trusted(arxiv_id: str, paper: dict, today: datetime.date) -> bool:
    """Peer-reviewed venue, or cited at least twice a month since it appeared on arXiv."""
    venue = paper.get("venue") or ""
    if venue and "arxiv" not in venue.lower():
        return True
    months = max(1, (today.year - 2000 - int(arxiv_id[:2])) * 12 + today.month - int(arxiv_id[2:4]))
    return (paper.get("citations") or 0) / months >= MIN_CITATIONS_PER_MONTH


def _get(url: str, body: bytes | None = None) -> dict:
    headers = {"User-Agent": "python-urllib", "Content-Type": "application/json"}
    if key := os.environ.get("S2_API_KEY"):
        headers["x-api-key"] = key
    for attempt in range(8):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=60))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except OSError:
            pass
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Semantic Scholar kept failing: {url}")


def citing(arxiv_id: str) -> dict[str, dict]:
    out, offset = {}, 0
    while True:
        page = _get(API.format(id=arxiv_id, fields=FIELDS, offset=offset))
        for item in page.get("data") or []:
            paper = item["citingPaper"]
            if citing_id := (paper.get("externalIds") or {}).get("ArXiv"):
                out[citing_id] = {
                    "title": paper.get("title"),
                    "venue": paper.get("venue") or "",
                    "citations": paper.get("citationCount") or 0,
                    "date": paper.get("publicationDate"),
                }
        if "next" not in page:
            return out
        offset = page["next"]
        time.sleep(1.5)


def lookup(arxiv_ids: list[str]) -> dict[str, dict]:
    """Metadata for specific papers (the benchmarks' own papers do not cite themselves)."""
    url = f"https://api.semanticscholar.org/graph/v1/paper/batch?fields={FIELDS}"
    body = json.dumps({"ids": [f"ARXIV:{i}" for i in arxiv_ids]}).encode()
    found = _get(url, body)
    return {
        i: {
            "title": p.get("title"),
            "venue": p.get("venue") or "",
            "citations": p.get("citationCount") or 0,
            "date": p.get("publicationDate"),
        }
        for i, p in zip(arxiv_ids, found)
        if p
    }


def refresh() -> dict[str, dict]:
    papers: dict[str, dict] = {}
    direct: dict[str, list[str]] = {}
    for path in sorted((ROOT / "benchmarks").glob("*.md")):
        if path.stem == "_global":
            continue
        meta = yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])
        match = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", meta.get("paper_url") or "")
        if meta.get("external_only") or not match:
            continue
        direct.setdefault(match.group(1), []).append(path.stem)
        found = citing(match.group(1))
        print(f"{path.stem:14s} cited by {len(found)} arXiv papers", flush=True)
        for citing_id, paper in found.items():
            papers.setdefault(citing_id, {**paper, "cites": []})["cites"].append(path.stem)
    # A verified citation can disappear from the reverse index. Still refresh the paper's eligibility.
    for fix in read_corrections(PAPERS.with_name("corrections.jsonl")):
        if "add" in fix or fix.get("set", {}).get("use_reported_overall"):
            direct.setdefault(fix["paper"], []).append(fix["benchmark"])
    for arxiv_id, paper in lookup(sorted(direct)).items():
        entry = papers.setdefault(arxiv_id, {**paper, "cites": []})
        entry["cites"] = sorted({*entry["cites"], *direct[arxiv_id]})
    return dict(sorted(papers.items()))


def main() -> None:
    papers = refresh()
    lines = [f"{json.dumps(key)}: {json.dumps(paper, ensure_ascii=False)}" for key, paper in papers.items()]
    PAPERS.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")  # one paper per line keeps diffs readable
    today = datetime.date.today()
    print(f"{len(papers)} papers, {sum(trusted(i, p, today) for i, p in papers.items())} pass the trust gate")


if __name__ == "__main__":
    main()
