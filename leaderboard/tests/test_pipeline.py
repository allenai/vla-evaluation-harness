"""The deterministic half of the leaderboard pipeline: table parsing, cell verification, grouping."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import aggregate
import extract
import papers
import tables

HTML = """
<article>
<div class="ltx_para"><p>We evaluate on LIBERO.</p></div>
<figure class="ltx_table" id="S4.T1"><figcaption>Table 1: LIBERO results.</figcaption>
<table class="ltx_tabular">
<tr class="ltx_tr"><th class="ltx_td">Method</th><th class="ltx_td" colspan="2">Suites</th><th class="ltx_td">Avg</th></tr>
<tr class="ltx_tr"><td class="ltx_td">OpenVLA <cite class="ltx_cite">[<a href="#bib.bib7">7</a>]</cite></td>
  <td class="ltx_td">84.7</td><td class="ltx_td"><math alttext="\\mathbf{88.4}\\pm 0.8">x</math></td><td class="ltx_td">86.55</td></tr>
</table></figure>
<figure class="ltx_table" id="S4.T2"><figcaption>Table 2: built from spans.</figcaption>
<span class="ltx_tabular">
<span class="ltx_tr"><span class="ltx_td ltx_rowspan ltx_rowspan_2">Ours <cite>[<a href="#bib.bib7">7</a>]</cite></span><span class="ltx_td">clean</span><span class="ltx_td">97.1</span></span>
<span class="ltx_tr"><span class="ltx_td">noisy</span><span class="ltx_td">90.0</span></span>
</span></figure>
<ul><li class="ltx_bibitem" id="bib.bib7">[7] Kim et al. OpenVLA. arXiv:2406.09246.</li></ul>
</article>
"""

LIBERO = {
    "metric": {"range": [0, 100]},
    "suites": ["libero_spatial", "libero_object", "libero_goal"],
    "aggregation": {"keys": ["libero_spatial", "libero_object"]},
}


def _record(**overrides):
    record = {
        "table": "S4.T1",
        "benchmark": "libero",
        "method_cell": [1, 0],
        "own_method": False,
        "variant": False,
        "deviation": "",
        "scores": [{"key": "libero_spatial", "cell": [1, 1]}, {"key": "libero_object", "cell": [1, 2]}],
        "overall_cell": [1, 3],
    }
    return record | overrides


def test_parse_reads_table_and_span_markup():
    parsed, bibliography = tables.parse(HTML)
    first, second = parsed
    assert first.grid[0] == ["Method", "Suites", "Suites", "Avg"]  # colspan repeats the header
    assert first.grid[1][1:] == ["84.7", "88.4± 0.8", "86.55"]  # math is read from its TeX source
    assert first.cites == {"1,0": ["bib.bib7"]}
    assert second.grid == [["Ours [ 7 ]", "clean", "97.1"], ["Ours [ 7 ]", "noisy", "90.0"]]  # rowspan carried down
    assert second.cites == {"0,0": ["bib.bib7"], "1,0": ["bib.bib7"]}
    assert "2406.09246" in bibliography["bib.bib7"]
    assert "[TABLE S4.T2]" in tables.paper_text(HTML)


def test_verify_reads_numbers_from_cells():
    table = tables.parse(HTML)[0][0]
    observation, reason = extract.verify(_record(), table, LIBERO)
    assert reason == ""
    assert observation["scores"] == {"libero_spatial": 84.7, "libero_object": 88.4}
    assert observation["overall"] == 86.55 and round(observation["mean"], 6) == 86.55
    assert observation["cites"] == ["bib.bib7"]


def test_verify_rejects_bad_pointers():
    table = tables.parse(HTML)[0][0]
    for record, expected in [
        (_record(method_cell=[1, 1]), "numeric"),
        (_record(scores=[{"key": "libero_spatial", "cell": [0, 1]}], overall_cell=None), "not a number"),
        (_record(scores=[{"key": "libero_spatial", "cell": [9, 9]}], overall_cell=None), "not a number"),
        (_record(method_cell=[0, 0], overall_cell=None), "row or column"),
        (_record(scores=[{"key": "libero_spatial", "cell": [1, 0]}], overall_cell=None), "not a number"),
        (_record(scores=[{"key": "libero_spatlal", "cell": [1, 1]}], overall_cell=None), "no scores"),
    ]:
        observation, reason = extract.verify(record, table, LIBERO)
        assert observation is None and expected in reason, reason


def test_number_accepts_score_cells_only():
    for cell, value in [("95.2", 95.2), ("97.1%", 97.1), ("95.2 ± 0.4", 95.2), ("88.0 (1.2)", 88.0), ("−3", -3.0)]:
        assert tables.number(cell) == value
    for cell in ["RT-1", "GR1", "[7]", "23/25", "", "–"]:
        assert tables.number(cell) is None


def test_normalize_strips_citations_and_tags():
    for label in ["π_0 (fine-tuned) [ 3 ]", "π₀ ( Black et al., 2024 )", "pi0 Black et al.", "Pi0†"]:
        assert aggregate.normalize(label) == "pi0"
    assert aggregate.normalize("OpenVLA-OFT (ours)") == "openvlaoft"
    assert aggregate.normalize("RoboFlamingo++") == "roboflamingo++"  # a different model from RoboFlamingo
    for label in ["GR-1 ( ICLR’24 )", "GR-1 (ICLR)", "GR-1 † (ArXiv)", "GR-1 ( 22 )"]:
        assert aggregate.normalize(label) == "gr1"


def _observation(label, score, **overrides):
    base = {"benchmark": "calvin", "table": "T1", "label": label, "own_method": False, "variant": False}
    return base | {"deviation": "", "scores": {}, "overall": score, "mean": None, "cites": []} | overrides


def test_aggregate_counts_each_paper_once_and_separates_copies():
    results = [
        {"paper": "2401.00001", "observations": [_observation("GR-1 (ours)", 3.06, own_method=True)]},
        {"paper": "2402.00002", "observations": [_observation("GR-1 [4]", 3.06), _observation("GR-1 [4]", 2.5)]},
        {"paper": "2403.00003", "observations": [_observation("GR-1", 3.3), _observation("GR-1", 1.0, variant=True)]},
        {"paper": "2404.00004", "observations": [_observation("GR-1", 0.5, deviation="ABCD split")]},
    ]
    models = {"wu2023gr1": {"name": "GR-1", "paper": "2401.00001", "names": ["gr1"]}}
    distributions, _ = aggregate.aggregate(results, {"gr1": "wu2023gr1"}, models)
    summary = distributions["calvin"]["wu2023gr1"]["metrics"]["overall"]
    assert summary["reports"] == {"2401.00001": 3.06, "2402.00002": 3.06, "2403.00003": 3.3}
    assert (summary["common"], summary["common_papers"]) == (3.06, 2)  # 3.3 is not folded into the copies
    assert summary["same"] == ["2401.00001", "2402.00002"]
    assert summary["median"] == 3.06 and summary["first_party"] == 3.06


def test_aggregate_resolves_ours_and_fraction_rates():
    rates = {"1_task": 0.9, "2_tasks": 0.8, "3_tasks": 0.7}
    results = [{"paper": "2401.00001", "observations": [_observation("Ours", 3.06, own_method=True, scores=rates)]}]
    models = {"wu2023gr1": {"name": "GR-1", "paper": "2401.00001", "names": ["gr1"]}}
    metrics = aggregate.aggregate(results, {"gr1": "wu2023gr1"}, models)[0]["calvin"]["wu2023gr1"]["metrics"]
    assert metrics["overall"]["first_party"] == 3.06  # average length is not a rate and stays as printed
    assert metrics["1_task"]["reports"] == {"2401.00001": 90.0}
    results[0]["observations"] = [_observation("Ours", 3.0, own_method=True, scores={"1_task": 0.5}, percent=True)]
    metrics = aggregate.aggregate(results, {"gr1": "wu2023gr1"}, models)[0]["calvin"]["wu2023gr1"]["metrics"]
    assert metrics["1_task"]["reports"] == {"2401.00001": 0.5}  # "0.5%" stays 0.5


def test_aggregate_preserves_fractional_observations_across_calls():
    rates = {"1_task": 0.005, "2_tasks": 0.004, "3_tasks": 0.003}
    row = _observation("GR-1", None, own_method=True, scores=rates)
    results = [{"paper": "2401.00001", "observations": [row]}]
    names = {"gr1": "wu2023gr1"}
    models = {"wu2023gr1": {"name": "GR-1", "paper": "2401.00001"}}

    for _ in range(2):
        distributions, _ = aggregate.aggregate(results, names, models)
        metrics = distributions["calvin"]["wu2023gr1"]["metrics"]
        assert metrics["1_task"]["reports"] == {"2401.00001": 0.5}
    assert row["scores"]["1_task"] == 0.005


def test_aggregate_pools_only_identifiable_models():
    results = [
        {
            "paper": f"240{n}.0000{n}",
            "observations": [
                _observation("Baseline", 2.0),
                _observation("NewNet w/o memory", 1.0, own_method=True),
                _observation("K=3", 1.5, own_method=True),
                _observation("NewNet (7B)", 3.0, own_method=n == 1, cites=[] if n == 1 else ["bib.bib1"]),
                _observation("NewNet (ours)", 4.0, own_method=True),
                _observation("Ours (7B)", 9.0, own_method=True),
                _observation("Ours (LaDA)", 5.0, own_method=True),
            ],
        }
        for n in (1, 2)
    ]
    models = {"a2024newnet": {"name": "NewNet", "paper": "2401.00001", "names": ["newnet"]}}
    calvin = aggregate.aggregate(results, {"newnet": "a2024newnet"}, models)[0]["calvin"]
    assert "baseline" not in calvin  # a role in each paper's table, not one shared policy
    assert not any("w/o" in key or "k=3" in key for key in calvin)  # settings, not models
    assert calvin["newnet7b"]["metrics"]["overall"]["papers"] == 2  # a named variant stays its own model
    assert calvin["newnet7b"]["name"] == "NewNet (7B)"
    assert calvin["a2024newnet"]["metrics"]["overall"]["reports"] == {"2401.00001": 4.0, "2402.00002": 4.0}
    assert "7b" not in calvin  # "Ours (7B)" names no model: neither folded into NewNet nor a row of its own
    assert calvin["lada"]["metrics"]["overall"]["papers"] == 2  # "Ours (LaDA)" names one


def test_trust_gate():
    today = datetime.date(2026, 12, 1)
    assert papers.trusted("2601.00001", {"venue": "Conference on Robot Learning", "citations": 0}, today)
    assert papers.trusted("2610.00001", {"venue": "arXiv.org", "citations": 4}, today)
    assert not papers.trusted("2501.00001", {"venue": "", "citations": 20}, today)


def test_corrections_override_the_extraction(tmp_path):
    results = [
        {
            "paper": "2401.00001",
            "observations": [
                _observation("A", 1.0, deviation="Only two suites evaluated."),
                _observation("B", 2.0),
                _observation("C", 3.0, table="T2"),
                _observation("D", 4.0, table="T3"),
                _observation("D", 4.0, table="T3", benchmark="vlabench"),
            ],
        }
    ]
    fixes = [
        {"paper": "2401.00001", "table": "T1", "label": "*", "set": {"deviation": ""}, "why": "subset is fine"},
        {"paper": "2401.00001", "table": "T2", "label": "C", "set": {"drop": True}, "why": "real-robot table"},
        {"paper": "2401.00001", "table": "T9", "label": "*", "set": {"variant": True}, "why": "gone"},
        {"paper": "2401.00001", "table": "T3", "label": "*", "benchmark": "vlabench", "set": {"variant": True}},
    ]
    path = tmp_path / "corrections.jsonl"
    path.write_text("\n".join(map(aggregate.json.dumps, fixes)), encoding="utf-8")
    stale = aggregate.apply_corrections(results, path)
    assert [(o["label"], o["deviation"]) for o in results[0]["observations"][:2]] == [("A", ""), ("B", "")]
    assert [o["variant"] for o in results[0]["observations"][2:]] == [False, True]  # only the named benchmark
    assert stale == ["2401.00001 T9 '*'"]


def test_build_reads_and_writes_utf8(tmp_path):
    script = Path(aggregate.__file__).with_name("build.py")
    subprocess.run(
        [
            sys.executable,
            "-X",
            "warn_default_encoding",
            "-W",
            "error::EncodingWarning",
            str(script),
            "-o",
            str(tmp_path),
        ],
        check=True,
    )
    data = json.loads((tmp_path / "data.json").read_text(encoding="utf-8"))
    assert isinstance(data["models"], dict)


def test_libero_overall_pools_unambiguous_suite_scores_without_intermediate_means():
    scores = {"libero_spatial": 20, "libero_object": 40, "libero_goal": 60, "libero_10": 80, "libero_90": 100}
    split = [
        _observation("pi0", None, benchmark="libero", table=f"T{i}", scores={key: value})
        for i, (key, value) in enumerate(scores.items(), 1)
    ]
    conflict = _observation("pi0", None, benchmark="libero", table="T6", scores={"libero_goal": 70})
    results = [
        {"paper": "2401.00001", "observations": [_observation("pi0", None, benchmark="libero", scores=scores)]},
        {"paper": "2402.00002", "observations": split},
        {"paper": "2403.00003", "observations": [*split, conflict]},
        {"paper": "2404.00004", "observations": [*split[:3], split[3] | {"label": "pi0 (fine-tuned)"}]},
    ]
    models = {"pi0": {"name": "pi0"}}
    metrics = aggregate.aggregate(results, {"pi0": "pi0"}, models)[0]["libero"]["pi0"]["metrics"]
    assert metrics["overall"]["reports"] == {"2401.00001": 50.0, "2402.00002": 50.0}


def test_libero_pro_means_pool_per_suite_tables():
    suites = ("goal", "spatial", "long", "object")
    split = [
        _observation("pi0", None, benchmark="libero_pro", table=f"T{i}", scores={f"{s}_pos": 10.0 * i})
        for i, s in enumerate(suites, 1)
    ]
    printed = {"mean_task": 1.0, "mean_pos": 20.0, "mean_sem": 95.0, "mean_obj": 96.0}
    results = [
        {"paper": "2401.00001", "observations": split},  # one suite per table: pooled into mean_pos
        {"paper": "2402.00002", "observations": [_observation("pi0", None, benchmark="libero_pro", scores=printed)]},
        {"paper": "2403.00003", "observations": split[:3]},  # three suites: no four-suite mean
    ]
    models = {"black2024pi0": {"name": "π₀", "paper": "2410.24164", "names": ["pi0"]}}
    metrics = aggregate.aggregate(results, {"pi0": "black2024pi0"}, models)[0]["libero_pro"]["black2024pi0"]["metrics"]
    assert metrics["mean_pos"]["reports"] == {"2401.00001": 25.0, "2402.00002": 20.0}
    assert metrics["overall"]["reports"] == {"2402.00002": 53.0}  # PEAR's four-type mean
    assert metrics["mean_pos_task"]["reports"] == {"2402.00002": 10.5}


def test_libero_pro_replacing_a_printed_mean_keeps_equal_scores_from_other_settings():
    def row(label, table, scores):
        return _observation(label, None, benchmark="libero_pro", table=table, scores=scores)

    split = [
        row("pi0", f"T{i}", {f"{suite}_pos": 10.0 * i})
        for i, suite in enumerate(("goal", "spatial", "long", "object"), 1)
    ]
    split.append(row("pi0", "T5", {"mean_pos": 60.0}))
    other = row("pi0 (fine-tuned)", "T6", {"mean_pos": 60.0})
    results = [
        {"paper": "2401.00001", "observations": split},
        {"paper": "2402.00002", "observations": [*split, other]},
    ]
    models = {"pi0": {"name": "pi0"}}
    metrics = aggregate.aggregate(results, {"pi0": "pi0"}, models)[0]["libero_pro"]["pi0"]["metrics"]
    assert metrics["mean_pos"]["reports"] == {"2401.00001": 25.0, "2402.00002": 60.0}


def test_libero_pro_never_pools_two_settings():
    suites = ("goal", "spatial", "long", "object")
    rows = [
        _observation(f"π_0 ({'zero-shot' if i < 2 else 'fine-tuned'})", None, benchmark="libero_pro", table=f"T{i}")
        | {"scores": {f"{suite}_pos": 10.0}}
        for i, suite in enumerate(suites)
    ]
    models = {"black2024pi0": {"name": "π₀", "paper": "2410.24164", "names": ["pi0"]}}
    results = [{"paper": "2401.00001", "observations": rows}]
    metrics = aggregate.aggregate(results, {"pi0": "black2024pi0"}, models)[0]["libero_pro"]["black2024pi0"]["metrics"]
    assert "mean_pos" not in metrics and "overall" not in metrics


def test_libero_pro_means_build_on_earlier_means():
    meta = extract.benchmarks()["libero_pro"]
    scores = {
        f"{suite}_{p}": v for suite in ("goal", "spatial", "long", "object") for p, v in (("pos", 20.0), ("task", 2.0))
    }
    assert aggregate.derive(scores, meta)["mean_pos_task"] == 11.0


def _review(**action):
    return {
        "paper": "2401.00001",
        "benchmark": "libero_pro",
        "source": "https://arxiv.org/html/2401.00001#S2.T1",
        "why": "Four perturbations",
        "by": "reviewer",
        **action,
    }


def test_reviewed_refresh_and_trust_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(papers, "ROOT", tmp_path)
    monkeypatch.setattr(papers, "PAPERS", tmp_path / "papers.json")
    fixes = [
        _review(add={"label": "Net", "overall": 85.0}),
        _review(paper="2401.00002", table="T1", label="Net", set={"use_reported_overall": True}),
        {"paper": "2401.00003", "table": "T1", "label": "*", "set": {"variant": True}},
    ]
    (tmp_path / "corrections.jsonl").write_text("\n".join(map(json.dumps, fixes)), encoding="utf-8")
    monkeypatch.setattr(papers, "lookup", lambda ids: {i: {"citations": 0} for i in ids})
    listed = papers.refresh()
    assert set(listed) == {"2401.00001", "2401.00002"}
    assert listed["2401.00001"]["cites"] == ["libero_pro"]
    observations = tmp_path / "observations.jsonl"
    observations.write_text("", encoding="utf-8")
    papers.PAPERS.write_text(json.dumps(listed), encoding="utf-8")
    assert not aggregate.trusted_results(observations, papers.PAPERS)
    listed["2401.00001"]["venue"] = "CoRL"
    papers.PAPERS.write_text(json.dumps(listed), encoding="utf-8")
    results = aggregate.trusted_results(observations, papers.PAPERS)
    assert [r["additions"] for r in results] == [[fixes[0]]]


@pytest.mark.parametrize("reported", [True, False])
def test_reviewed_overall_fills_gaps_and_yields_to_extracted_parts(tmp_path, reported):
    models = {"net": {"name": "Net", "paper": None}}
    obs = _observation("Net", 85.0, benchmark="libero_pro")
    result = {"paper": "2401.00001", "observations": [obs]}
    assert not aggregate.aggregate([result], {}, models)[0]
    fix = (
        _review(table="T1", label="Net", set={"use_reported_overall": True})
        if reported
        else _review(add={"label": "Net", "overall": 99.0})
    )
    path = tmp_path / "corrections.jsonl"
    path.write_text(json.dumps(fix), encoding="utf-8")
    assert not aggregate.apply_corrections([result], path)
    metrics = aggregate.aggregate([result], {}, models)[0]["libero_pro"]["net"]["metrics"]
    assert metrics["overall"]["reports"] == {"2401.00001": 85.0 if reported else 99.0}
    assert metrics["overall"]["sources"]["2401.00001"]["url"] == fix["source"]
    obs["scores"] = dict.fromkeys(["mean_pos", "mean_task", "mean_obj", "mean_sem"], 70.0)
    metrics = aggregate.aggregate([result], {}, models)[0]["libero_pro"]["net"]["metrics"]
    assert metrics["overall"]["reports"] == {"2401.00001": 70.0}
    assert "sources" not in metrics["overall"]


def test_reviewed_addition_reuses_a_model_from_another_paper():
    fix = _review(add={"label": "starvlagr00t", "mean_pos": 0.0})
    manual = {"paper": fix["paper"], "observations": [], "additions": [fix]}
    obs = _observation("StarVLA-GR00T", 3.1, own_method=True)
    extracted = {"paper": "2402.00002", "observations": [obs]}
    board = aggregate.aggregate([manual, extracted], {}, {})[0]
    model = board["libero_pro"]["starvlagr00t"]
    assert model["name"] == "StarVLA-GR00T"
    assert model["paper"] == extracted["paper"]
    assert model["metrics"]["mean_pos"]["reports"] == {fix["paper"]: 0.0}

    obs["variant"] = True
    with pytest.raises(ValueError, match="Unregistered model"):
        aggregate.aggregate([manual, extracted], {}, {})


def test_reviewed_overall_disambiguates_settings_and_follows_reextraction(tmp_path):
    rows = [_observation("Net", 90.0, benchmark="libero_pro", cells={"overall": [row, 1]}) for row in (1, 2)]
    result = {"paper": "2401.00001", "observations": rows}
    path = tmp_path / "corrections.jsonl"
    fix = _review(table="T1", label="Net", set={"use_reported_overall": True})
    path.write_text(json.dumps(fix), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        aggregate.apply_corrections([result], path)
    path.write_text(json.dumps(fix | {"overall_cell": [2, 1]}), encoding="utf-8")
    assert not aggregate.apply_corrections([result], path)
    rows[1]["overall"] = 0.0
    board = aggregate.aggregate([result], {}, {"net": {"name": "Net"}})[0]["libero_pro"]
    assert board["net"]["metrics"]["overall"]["median"] == 0.0


def test_corrections_require_one_action_and_review_evidence(tmp_path):
    path = tmp_path / "corrections.jsonl"
    fix = _review(add={"label": "Net", "overall": 80})
    for invalid in (fix | {"source": ""}, fix | {"set": {"drop": True}}, _review(set={"overall": 80})):
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            aggregate.apply_corrections([], path)


def test_reviewed_score_validation():
    benchmarks = extract.benchmarks()
    meta = benchmarks["libero_pro"]
    for scores in ({"typo": 80}, {"overall": 101}, {"mean_obj": -1}, {"mean_task": True}):
        with pytest.raises(ValueError):
            aggregate.reviewed_scores(scores, meta)
    assert aggregate.reviewed_scores({"overall": 80}, meta) == {"overall": 80}
    with pytest.raises(ValueError):
        aggregate.reviewed_scores({"overall": 80}, benchmarks["robocasa"])
    with pytest.raises(ValueError):
        aggregate.reviewed_scores({"overall": 80}, {"external_only": True})


def test_reviewed_libero_pro_results():
    results = [
        json.loads(line) for line in (aggregate.DATA / "observations.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert not aggregate.apply_corrections(results, aggregate.DATA / "corrections.jsonl")
    results = [r for r in results if r["paper"] in {"2612.22941", "2612.17172"}]
    board = aggregate.aggregate(results, *aggregate.load_models(aggregate.ROOT / "models.json"))[0]["libero_pro"]
    astra = board["astrapearmax"]["metrics"]["overall"]
    assert astra["reports"]["2612.17172"] == 73.1
    assert astra["first_party"] is None
    assert board["starvlafast"]["metrics"]["overall"]["reports"]["2612.22941"] == 44.34
    assert board["starvlagr00t"]["metrics"]["mean_pos"]["reports"]["2612.22941"] == 0.0
    fast = board["spar9bfast"]["metrics"]
    assert fast["overall"]["reports"]["2612.22941"] == 80.25
    assert fast["mean_pos_task"]["reports"]["2612.22941"] == 71.55
    assert board["spar9bthink"]["metrics"]["overall"]["reports"]["2612.22941"] == 78.11


def test_reviewed_suite_scores_take_precedence_over_reported_overall():
    scores = {
        f"{suite}_{axis}": value
        for suite in ("goal", "spatial", "long", "object")
        for axis, value in (("task", 70), ("pos", 80), ("sem", 95), ("obj", 85))
    }
    reviewed = aggregate.reviewed_scores({**scores, "overall": 99}, extract.benchmarks()["libero_pro"])
    assert reviewed["mean_pos_task"] == 75
    assert reviewed["overall"] == 82.5
