"""Result collector: aggregates episode results into task and benchmark summaries."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, UTC
from typing import Any, NotRequired, TypedDict


class EpisodeResult(TypedDict):
    """Single episode result.

    ``metrics`` holds benchmark-defined values (e.g. ``success``,
    ``completed_subtasks``) declared via :meth:`Benchmark.get_metric_keys`.
    """

    episode_id: int
    metrics: dict[str, Any]
    steps: NotRequired[int]
    elapsed_sec: NotRequired[float]
    failure_reason: NotRequired[str | None]
    failure_detail: NotRequired[str | None]
    rt_metrics: NotRequired[dict[str, Any]]  # live runner only (action-buffer + control-rate stats)


class TaskResult(TypedDict):
    """Per-task aggregate.  ``{agg}_{key}`` fields added by :func:`_aggregate_metrics`."""

    task: str
    episodes: list[EpisodeResult]
    num_episodes: int
    num_errors: NotRequired[int]
    avg_steps: float


class _ErrorSummary(TypedDict):
    num_episodes_total: int
    num_errors: int
    error_rate: float
    error_counts: dict[str, int]


class BenchmarkResult(_ErrorSummary):
    """Top-level result.  ``{agg}_{key}`` fields added by :func:`_aggregate_metrics`."""

    benchmark: str
    mode: str
    harness_version: str
    created_at: str
    tasks: list[TaskResult]
    config: dict[str, Any]
    seed: NotRequired[int | None]
    metric_keys: NotRequired[dict[str, str]]


_AGG_FNS: dict[str, Any] = {
    "mean": lambda vals: sum(vals) / len(vals) if vals else 0.0,
    "sum": sum,
    "max": lambda vals: max(vals) if vals else 0.0,
    "min": lambda vals: min(vals) if vals else 0.0,
}


def _extract_seed(config: dict[str, Any]) -> int | None:
    """Extract seed from config params, or None."""
    return config.get("params", {}).get("seed")


def _build_task_result(task_name: str, episodes: list, metric_keys: dict[str, str]) -> TaskResult:
    """Build a TaskResult with aggregated metrics from all episodes.

    Each metric uses the episodes that recorded it, including explicit error scores.
    """
    num_errors = sum(1 for e in episodes if e.get("failure_reason"))
    total_steps = sum(e.get("steps", 0) for e in episodes)
    n = len(episodes) or 1
    result = TaskResult(
        task=task_name,
        episodes=episodes,
        num_episodes=len(episodes),
        avg_steps=total_steps / n,
    )
    if num_errors:
        result["num_errors"] = num_errors
    _aggregate_metrics(result, episodes, metric_keys)
    return result


def _aggregate_metrics(result: Any, episodes: Any, metric_keys: dict[str, str]) -> None:
    """Compute metric aggregates from ``episode["metrics"]`` and insert into *result*."""
    for key, agg_type in metric_keys.items():
        values = [
            m[key]
            for e in episodes
            if isinstance((m := e.get("metrics", {})), dict) and key in m and isinstance(m[key], (int, float, bool))
        ]
        fn = _AGG_FNS.get(agg_type)
        if fn is not None and values:
            result[f"{agg_type}_{key}"] = round(fn(values), 4)


def _error_summary(episodes: list) -> _ErrorSummary:
    """Summarize the same counted episodes used for metrics, after skips and retries."""
    counts = Counter(ep["failure_reason"] for ep in episodes if ep.get("failure_reason"))
    total = len(episodes)
    errors = sum(counts.values())
    return {
        "num_episodes_total": total,
        "num_errors": errors,
        "error_rate": errors / total if total else 0.0,
        "error_counts": dict(counts),
    }


def print_benchmark_summary(result: Mapping[str, Any]) -> None:
    """Show the same scores and error diagnostics for live runs and exports."""
    from rich.console import Console

    console = Console(highlight=False)
    rate = result.get("mean_success", 0.0)
    rate_color = "green" if rate >= 0.5 else "red"
    console.print(f"\n{'=' * 60}")
    console.print(f"[bold]Benchmark: {result['benchmark']}[/bold] (mode: {result.get('mode')})")
    console.print(f"{'=' * 60}")
    for task in result["tasks"]:
        n = task["num_episodes"]
        errs = task.get("num_errors", 0)
        successes = round(task.get("mean_success", 0.0) * n)
        tr = task.get("mean_success", 0.0)
        tc = "green" if tr >= 0.5 else "red"
        err_tag = f" [yellow]⚠ {errs} error{'s' if errs != 1 else ''}[/yellow]" if errs else ""
        console.print(f"  {task['task']:40s} [{tc}]{tr:6.1%}[/{tc}] ({successes}/{n}){err_tag}")
    console.print(f"{'─' * 60}")
    console.print(f"  {'Overall success':40s} [{rate_color}]{rate:6.1%}[/{rate_color}]")
    metric_keys = result.get("metric_keys", {})
    for key, agg in metric_keys.items():
        field = f"{agg}_{key}"
        if field != "mean_success" and field in result:
            console.print(f"  {field:40s} {result[field]:.4f}", markup=False)
    if result["num_errors"]:
        console.print(
            f"  [bold yellow]⚠ Harness errors in {result['num_errors']}/{result['num_episodes_total']} "
            f"episodes ({result['error_rate']:.1%})[/bold yellow]"
        )
        for reason, count in sorted(result["error_counts"].items()):
            console.print(f"    {reason:38s} {count}", markup=False)
        console.print("  Errors count against success. Review them before comparing scores.")
        missing = {
            key
            for task in result["tasks"]
            for ep in task["episodes"]
            if ep.get("failure_reason")
            for key in metric_keys.keys() - ep["metrics"].keys()
        }
        if missing:
            console.print(f"  Some errored episodes lack values for {', '.join(sorted(missing))}.", markup=False)
    console.print(f"{'=' * 60}\n")


class ResultCollector:
    """Aggregates episode results into task-level and benchmark-level metrics.

    Records are organized hierarchically: episode → task → benchmark.

    Benchmark-defined metrics live under ``episode["metrics"]`` and are
    aggregated according to ``metric_keys`` (e.g. ``{"success": "mean"}``
    produces ``mean_success`` at task and benchmark level).
    """

    def __init__(self, benchmark_name: str, mode: str = "sync", metric_keys: dict[str, str] | None = None) -> None:
        self.benchmark_name = benchmark_name
        self.mode = mode
        self.metric_keys = metric_keys or {}
        self._episodes: dict[str, list[EpisodeResult]] = {}  # task -> episodes
        self._errors = 0

    @property
    def error_count(self) -> int:
        """Count of episodes with a failure_reason across all tasks."""
        return self._errors

    def record(self, task_name: str, episode_result: EpisodeResult) -> None:
        """Record a single episode result."""
        # Normalize numpy scalars inside metrics to JSON-serializable Python types
        metrics = episode_result.get("metrics", {})
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                if hasattr(v, "item"):
                    try:
                        metrics[k] = v.item()
                    except (ValueError, RuntimeError):  # numpy / torch array of several elements: kept as a list
                        metrics[k] = v.tolist()
        if task_name not in self._episodes:
            self._episodes[task_name] = []
        self._episodes[task_name].append(episode_result)
        self._errors += bool(episode_result.get("failure_reason"))

    def get_task_result(self, task_name: str) -> TaskResult:
        """Aggregate results for a single task."""
        return _build_task_result(task_name, self._episodes.get(task_name, []), self.metric_keys)

    def get_benchmark_result(self, config: dict[str, Any] | None = None) -> BenchmarkResult:
        """Aggregate results for the entire benchmark."""
        from vla_eval import __version__

        tasks = [self.get_task_result(t) for t in self._episodes]
        all_episodes = [e for eps in self._episodes.values() for e in eps]

        config = config or {}
        result = BenchmarkResult(
            benchmark=self.benchmark_name,
            mode=self.mode,
            harness_version=__version__,
            created_at=datetime.now(UTC).isoformat(),
            tasks=tasks,
            config=config,
            **_error_summary(all_episodes),
        )

        # Promote seed to top level for reproducibility
        seed = _extract_seed(config)
        if seed is not None:
            result["seed"] = seed

        # Store metric_keys and add benchmark-level aggregates
        if self.metric_keys:
            result["metric_keys"] = self.metric_keys
            _aggregate_metrics(result, all_episodes, self.metric_keys)

        return result

    def print_summary(self) -> None:
        """Print a human-readable summary table."""
        print_benchmark_summary(self.get_benchmark_result())

    def to_json(self, config: dict[str, Any] | None = None) -> str:
        """Serialize benchmark result to JSON."""
        return json.dumps(self.get_benchmark_result(config), indent=2, default=str)
