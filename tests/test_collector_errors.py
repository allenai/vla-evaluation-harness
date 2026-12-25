"""Harness errors stay in the success denominator but are surfaced at the top level."""

from __future__ import annotations

from typing import Any, cast

from vla_eval.results.collector import EpisodeResult, ResultCollector


def _collector(*failure_reasons: str | None) -> ResultCollector:
    c = ResultCollector(benchmark_name="B", mode="sync", metric_keys={"success": "mean"})
    for i, reason in enumerate(failure_reasons):
        ep: dict[str, Any] = {"episode_id": i, "metrics": {"success": reason is None}}
        if reason:
            ep["failure_reason"] = reason
        c.record("task", cast(EpisodeResult, ep))
    return c


def test_num_errors_promoted_to_benchmark_level() -> None:
    result = _collector(None, "timeout", None, "exception").get_benchmark_result()
    assert result["num_errors"] == 2
    assert result["num_episodes_total"] == 4
    assert result["error_counts"] == {"timeout": 1, "exception": 1}
    assert result["error_rate"] == 0.5
    assert result.get("mean_success") == 0.5  # errors still count as failures


def test_num_errors_present_when_zero() -> None:
    for collector in (_collector(), _collector(None, None)):
        result = collector.get_benchmark_result()
        assert result["num_errors"] == result["error_rate"] == 0
        assert result["error_counts"] == {}


def test_unscored_errors_leave_signed_and_task_specific_metrics_alone(capsys):
    keys = {"success": "mean", "return": "mean", "score": "mean"}
    c = ResultCollector("B", metric_keys=keys)
    c.record("task", {"episode_id": 0, "metrics": {"success": False, "return": -10}})
    c.record("task", {"episode_id": 1, "metrics": {"success": False}, "failure_reason": "timeout"})
    result = c.get_benchmark_result()
    assert result.get("mean_return") == -10
    assert "mean_score" not in result
    c.print_summary()
    output = capsys.readouterr().out
    assert "1/2 episodes (50.0%)" in output and "timeout" in output
    assert "return, score" in output
