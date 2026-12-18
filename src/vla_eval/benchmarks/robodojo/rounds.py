"""RoboDojo Verified round accounting, independent of Kit and the policy."""

from __future__ import annotations

from typing import Any

from websockets.exceptions import WebSocketException

from vla_eval.benchmarks.base import VectorBenchmarkAbort
from vla_eval.runners.base import EpisodeSkipped
from vla_eval.types import EpisodeResult


def close_scene(env: Any) -> None:
    """Upstream closes the previous scene outside the next batch's failure handler."""
    try:
        env.close()
    except Exception as exc:
        raise VectorBenchmarkAbort(f"RoboDojo failed to close the previous scene: {exc}") from exc


def is_infra_error(exc: Exception) -> bool:
    # main.py:_is_fatal_infra_error. ConnectionError and TimeoutError are OSError subclasses.
    return isinstance(exc, (ImportError, OSError, WebSocketException)) or type(exc).__name__ == "ResultStoreError"


def failed_batch(
    slots: list[int],
    seeds: list[int | None],
    assigned: dict[int, int],
    unstable: set[int],
    error: Exception,
    *,
    retry_empty: bool,
) -> tuple[dict[int, EpisodeResult], dict[int, EpisodeSkipped]]:
    """EvalEnv.record_batch_failure counts every assigned, stable slot, even one that ended earlier."""
    results: dict[int, EpisodeResult] = {}
    skips = {}
    reason = f"{type(error).__name__}: {error}"[:500]
    for slot in slots:
        seed = seeds[slot]
        if seed is None:
            skips[slot] = EpisodeSkipped("no layout assigned", retry=retry_empty)
        elif assigned.get(slot) != seed or slot in unstable:
            # reset may have raised partway through assigning layouts.
            skips[slot] = EpisodeSkipped(f"layout {seed} unstable or unassigned", metrics={"layout_ids": [seed]})
        else:
            results[slot] = {"success": False, "score": 0.0, "layout_id": seed, "error": reason}
    return results, skips


def physx_rerun(
    seeds: list[int | None], broken: set[int], unstable_seeds: set[int], queue: list[int]
) -> tuple[list[int | None] | None, list[int]]:
    """Refill broken slots in place. Only reset instability has spent a sibling's seed at this point."""
    rerun = seeds.copy()
    spent = []
    for i, seed in enumerate(seeds):
        if seed is not None and (i in broken or seed in unstable_seeds):
            spent.append(seed)
            rerun[i] = queue.pop(0) if i in broken and queue else None
    return (rerun if any(seed is not None for seed in rerun) else None), spent
