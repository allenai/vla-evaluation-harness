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
    num_slots: int, assigned: dict[int, int], broken: set[int], unstable_seeds: set[int], queue: list[int]
) -> tuple[list[int | None] | None, list[int]]:
    """Rebuild a PhysX retry from the layouts reset actually assigned to slots."""
    rerun: list[int | None] = [None] * num_slots
    spent: list[int] = []
    for slot, seed in sorted(assigned.items()):
        if slot in broken or seed in unstable_seeds:
            spent.append(seed)
            if slot in broken and queue:
                rerun[slot] = queue.pop(0)
        else:
            rerun[slot] = seed
    return (rerun if any(seed is not None for seed in rerun) else None), spent
