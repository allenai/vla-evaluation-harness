# /// script
# requires-python = ">=3.11"
# dependencies = ["beautifulsoup4>=4.12", "lxml>=5"]
#
# [tool.ty.rules]
# unresolved-import = "ignore"
# ///
"""Fetch an arXiv paper's HTML and turn its tables into plain cell grids.

uv run tables.py 2502.19645            # list tables and matched benchmarks
uv run tables.py 2502.19645 --show S4.T1
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "html"

_TEX = [
    (r"\\[hv]?phantom\s*\{[^{}]*\}", ""),  # invisible padding that aligns a column: "\phantom{0}6.0"
    (r"\\pm", "±"),
    (r"\\%", "%"),
    (r"\\(?:right)?arrow|\\to(?![a-z])", "→"),
    (r"\\uparrow", "↑"),
    (r"\\downarrow", "↓"),
    (r"\\pi(?![a-z])", "π"),
    (r"\\times", "×"),
    (r"\\[a-zA-Z]+", ""),
    (r"[{}$]", ""),
]


def fetch(arxiv_id: str, cache: Path = CACHE) -> Path | None:
    """Download arxiv.org/html/<id> once; None when the paper has no HTML."""
    path, missing = cache / f"{arxiv_id}.html", cache / f"{arxiv_id}.html.none"
    if path.exists():
        return path
    if missing.exists():
        return None
    cache.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(f"https://arxiv.org/html/{arxiv_id}", headers={"User-Agent": "python-urllib"})
    for attempt in range(3):
        try:
            body = urllib.request.urlopen(request, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                missing.touch()
                return None
            time.sleep(20 * (attempt + 1))
        except OSError:
            time.sleep(10)
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.rename(path)
            return path
    raise RuntimeError(f"could not fetch arXiv HTML for {arxiv_id}")


@dataclass
class Table:
    id: str
    caption: str
    grid: list[list[str]]
    cites: dict[str, list[str]] = field(default_factory=dict)  # "r,c" -> bibliography ids

    def render(self) -> str:
        lines = [
            f"r{r}: " + " | ".join(f"[c{c}] {cell}" for c, cell in enumerate(row)) for r, row in enumerate(self.grid)
        ]
        return "\n".join(lines)


def _attr(node: Tag, name: str) -> str:
    """An attribute as one string ("" when absent); bs4 returns lists for multi-valued ones."""
    value = node.get(name) or ""
    return value if isinstance(value, str) else " ".join(value)


def _text(node: Tag) -> str:
    node = BeautifulSoup(str(node), "lxml")
    for math in node.find_all("math"):
        tex = _attr(math, "alttext") or math.get_text(" ")
        for pattern, replacement in _TEX:
            tex = re.sub(pattern, replacement, tex)
        math.replace_with(tex)
    # ltx_phantom: the same padding outside math, e.g. a hidden "0" before "6.0%"
    for junk in node.find_all(["script", "style", "annotation"]) + node.find_all(class_="ltx_phantom"):
        junk.decompose()
    return re.sub(r"\s+", " ", node.get_text(" ")).strip()


def _span(cell: Tag, kind: str) -> int:
    """colspan/rowspan from the attribute, or LaTeXML's `ltx_colspan_3` class on span-built tables."""
    if value := _attr(cell, kind):
        return int(value)
    match = re.search(rf"\bltx_{kind}_(\d+)\b", _attr(cell, "class"))
    return int(match.group(1)) if match else 1


def _inside(node: Tag, css_class: str) -> Tag | None:
    return node.find_parent(class_=css_class)


def _grid(tabular: Tag) -> tuple[list[list[str]], dict[str, list[str]]]:
    # LaTeXML builds tables from <table>/<tr>/<td> or, inside resized boxes, from spans with the same classes.
    rows = [tr for tr in tabular.find_all(class_="ltx_tr") if _inside(tr, "ltx_tabular") is tabular]
    grid: list[list[str]] = []
    cites: dict[str, list[str]] = {}
    carry: dict[int, tuple[int, str, list[str]]] = {}  # column -> (rows left, text, cited refs) for rowspans
    for r, tr in enumerate(rows):
        row: list[str] = []
        cells = [cell for cell in tr.find_all(class_=["ltx_td", "ltx_th"]) if _inside(cell, "ltx_tr") is tr]
        c = 0
        for cell in cells + [None]:
            while c in carry:
                left, text, refs = carry.pop(c)
                row.append(text)
                if refs:
                    cites[f"{r},{c}"] = refs
                if left > 1:
                    carry[c] = (left - 1, text, refs)
                c += 1
            if cell is None:
                break
            text = _text(cell)
            refs = [_attr(a, "href").split("#")[-1] for a in cell.select("cite a[href*='#bib']")]
            rowspan = _span(cell, "rowspan")
            for _ in range(_span(cell, "colspan")):
                row.append(text)
                if refs:
                    cites[f"{r},{c}"] = refs
                if rowspan > 1:
                    carry[c] = (rowspan - 1, text, refs)
                c += 1
        grid.append(row)
    width = max((len(row) for row in grid), default=0)
    return [row + [""] * (width - len(row)) for row in grid], cites


def _figures(soup: BeautifulSoup) -> list[tuple[Tag, list[Table]]]:
    out, count = [], 0
    for figure in soup.select("figure"):
        if figure.find_parent("figure"):
            continue  # subfigure or subtable; its tabulars are read through the parent
        caption = figure.find("figcaption")
        tabulars = [t for t in figure.select(".ltx_tabular") if not _inside(t, "ltx_tabular")]
        # authors also put tables in figure environments, next to layout grids that hold only images
        layout_only = "ltx_table" not in _attr(figure, "class")
        tables = []
        for n, tabular in enumerate(tabulars):
            grid, cites = _grid(tabular)
            if len(grid) < 2 or (layout_only and not any(number(cell) is not None for row in grid for cell in row)):
                continue
            table_id = (_attr(figure, "id") or f"T{count}") + (f".{n}" if len(tabulars) > 1 else "")
            tables.append(Table(table_id, _text(caption) if caption else "", grid, cites))
            count += 1
        out.append((figure, tables))
    return out


def parse(html: str) -> tuple[list[Table], dict[str, str]]:
    """Return (tables, bibliography id -> entry text)."""
    soup = BeautifulSoup(html, "lxml")
    bibliography = {_attr(li, "id"): _text(li) for li in soup.select("li.ltx_bibitem[id]")}
    return [table for _, tables in _figures(soup) for table in tables], bibliography


def paper_text(html: str) -> str:
    """The paper as plain text, each table replaced by its indexed cell grid."""
    soup = BeautifulSoup(html, "lxml")
    rendered = {id(figure): tables for figure, tables in _figures(soup)}
    blocks = []
    for node in soup.select("h1, h2, h3, h4, h5, h6, div.ltx_para, figure, li.ltx_bibitem"):
        if node.find_parent("figure") or (node.name != "figure" and node.find_parent(class_="ltx_para")):
            continue
        if node.name != "figure":
            blocks.append(("#" * int(node.name[1]) + " " if node.name[0] == "h" else "") + _text(node))
        elif tables := rendered.get(id(node)):
            blocks += [f"[TABLE {t.id}]\nCaption: {t.caption}\n{t.render()}\n[END TABLE {t.id}]" for t in tables]
        elif caption := node.find("figcaption"):
            blocks.append(f"[FIGURE] {_text(caption)}")
    return "\n\n".join(block for block in blocks if block.strip())


# "∗" (U+2217) is the footnote asterisk as LaTeXML writes it
_NUMBER = re.compile(r"([−-]?\d+(?:\.\d+)?)\s*%?\s*(?:[±(\[†‡*∗↑↓+].*)?")


def number(cell: str) -> float | None:
    """The value of a score cell: '95.2 ± 0.4' -> 95.2, '97.1%' -> 97.1; None for labels such as 'RT-1'."""
    match = _NUMBER.fullmatch(cell.replace(",", "").strip())
    return float(match.group(1).replace("−", "-")) if match else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("arxiv_id")
    parser.add_argument("--show")
    args = parser.parse_args()
    path = fetch(args.arxiv_id)
    if path is None:
        raise SystemExit("no arXiv HTML")
    tables, bibliography = parse(path.read_text(encoding="utf-8", errors="replace"))
    for table in tables:
        if args.show == table.id:
            print(table.caption, table.render(), json.dumps(asdict(table)["cites"]), sep="\n")
        elif not args.show:
            print(f"{table.id:10s} {len(table.grid)}x{len(table.grid[0])}  {table.caption[:90]}")
    print(f"{len(tables)} tables, {len(bibliography)} references")


if __name__ == "__main__":
    main()
