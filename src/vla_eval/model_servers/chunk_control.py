"""Chunk execution under simulated inference latency: sync hold, async queue and RTC, as episode-daemon loops.

``ChunkControlServer`` answers every observation of a sync (sim-time) episode with one control step from an action
queue it refills from ``predict_chunk``.  Latency is a frozen per-model number of seconds, never the wall time of the
call (``ep.call`` takes no sim time), so results do not depend on the GPU or on load.  Observation ``k`` is the sim
instant ``k * step_dt``; with ``hz = 1 / step_dt`` and ``D = ceil(latency_s * hz)``:

* ``sync``: when the queue is empty, infer on this observation, queue the first ``chunk_size`` actions and send the
  first with ``wait_s = latency_s``: the benchmark advances its world that long with the arm held, then acts.
* ``async``: when ``len(queue) <= ceil(threshold * chunk_size)`` and nothing is in flight, infer on this observation;
  the chunk is usable from observation ``k + D``.  Then the actions dequeued since the request are dropped from its
  front, the overlap with the queue is blended ``old_weight * old + (1 - old_weight) * new`` and the rest appended.
* ``rtc``: as async, but the request carries the unexecuted original actions (``prev_chunk_left_over``) and ``D``
  (``inference_delay_steps``); on arrival the first ``D`` actions are dropped and the queue replaced, unblended.

With the queue empty the step is ``zero`` (sync) or the last executed action (async, RTC), sent with
``hold_robot`` so the benchmark freezes the arm while the world moves.  This is LIBERO-Dynamic's protocol
(``scripts/realtime_eval`` in its evaluation package, after LeRobot's async inference and RTC action queue); a
benchmark that ignores ``wait_s`` / ``hold_robot`` sees plain actions.
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import anyio
import anyio.to_thread
import numpy as np

from vla_eval.model_servers.base import Row, Rows
from vla_eval.model_servers.daemons import DaemonModelServer, EpisodeContext
from vla_eval.recording import StepRecorder
from vla_eval.types import EpisodeResult, Observation

Control = Literal["sync", "async", "rtc"]
EmptyAction = Literal["zero", "repeat_last"]

logger = logging.getLogger(__name__)


class ChunkQueue:
    """The executable action queue (the authors' ``ActionRuntime``): float32 rows, each with the policy's original
    action (what RTC conditions on), counting dequeued policy actions and empty-queue steps."""

    def __init__(self, action_dim: int) -> None:
        self.action_dim = action_dim
        self.actions: list[np.ndarray] = []
        self.originals: list[np.ndarray] = []
        self.last = np.zeros(action_dim, np.float32)
        self.dequeued = 0  # policy actions executed
        self.underflow = {"startup": 0, "steady": 0}

    def __len__(self) -> int:
        return len(self.actions)

    def _rows(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, np.float32)
        return (chunk.reshape(1, -1) if chunk.ndim == 1 else chunk)[:, : self.action_dim]

    def left_over(self) -> np.ndarray:
        """The queued original actions (RTC's ``prev_chunk_left_over``)."""
        if not self.originals:
            return np.zeros((0, self.action_dim), np.float32)
        return np.asarray(self.originals, np.float32)

    def append(self, chunk: np.ndarray, original: np.ndarray | None = None) -> None:
        rows = self._rows(chunk)
        orig = rows if original is None else self._rows(original)
        self.actions.extend(rows)
        self.originals.extend(orig[: len(rows)])

    def merge_weighted(
        self, chunk: np.ndarray, drop: int, old_weight: float = 0.3, original: np.ndarray | None = None
    ) -> dict[str, int]:
        """Drop ``drop`` leading actions, blend the overlap with the queue, append the rest (the queue's tail beyond
        the chunk is discarded, as LeRobot's)."""
        rows = self._rows(chunk)
        orig = rows if original is None else self._rows(original)
        dropped = min(max(0, drop), len(rows))
        usable, usable_orig = rows[dropped:], orig[dropped:]
        overlap = min(len(self.actions), len(usable))
        merged = [old_weight * self.actions[i] + (1.0 - old_weight) * usable[i] for i in range(overlap)]
        self.actions = [np.asarray(a, np.float32) for a in merged] + list(usable[overlap:])
        self.originals = list(usable_orig)
        return {"dropped": dropped, "overlap": overlap, "appended": len(usable) - overlap}

    def replace(self, chunk: np.ndarray, drop: int, original: np.ndarray | None = None) -> dict[str, int]:
        rows = self._rows(chunk)
        orig = rows if original is None else self._rows(original)
        dropped = min(max(0, drop), len(rows))
        self.actions, self.originals = list(rows[dropped:]), list(orig[dropped:])
        return {"dropped": dropped, "overlap": 0, "appended": len(self.actions)}

    def pop(self, empty: EmptyAction) -> tuple[np.ndarray, bool]:
        """The next action and whether the queue was empty (then ``zero`` or the last executed action)."""
        if self.actions:
            action = self.actions.pop(0)
            self.originals.pop(0)
            self.dequeued += 1
            underflow = False
        else:
            self.underflow["steady" if self.dequeued else "startup"] += 1
            action = np.zeros(self.action_dim, np.float32) if empty == "zero" else self.last.copy()
            underflow = True
        self.last = np.array(action, np.float32, copy=True)
        return action, underflow


@dataclass(eq=False)
class _Request:
    step: int  # the observation it was made from
    available: int  # first step its chunk may be used
    dequeued: int  # the queue's dequeued count at submission
    left_over: np.ndarray
    done: anyio.Event = field(default_factory=anyio.Event)
    chunk: np.ndarray | None = None
    original: np.ndarray | None = None


class ChunkControlServer(DaemonModelServer):
    """Sync hold, async queue or RTC execution of ``predict_chunk`` under a frozen latency (sync episodes only).

    Override ``predict_chunk`` (model thread; a ``[T, A]`` chunk, ``T >= chunk_size``).  For ``control="rtc"`` also
    set ``supports_rtc = True`` and honour its ``prev_chunk_left_over`` / ``inference_delay_steps`` arguments
    (optionally return ``{"actions", "original_actions"}``); without it an RTC episode fails to start.

    Args:
        control: ``sync``, ``async`` or ``rtc``.
        chunk_size: K, the leading actions of each returned chunk that are executed.
        latency_s: Simulated inference latency in seconds (a frozen per-model value).
        threshold: async / RTC request trigger, ``len(queue) <= ceil(threshold * chunk_size)``.
        old_weight: async blend weight of the queued action (LeRobot's ``weighted_average``: 0.3).
        empty_action: Action on an empty queue; default ``zero`` for sync, ``repeat_last`` otherwise.
        hold_on_underflow: Ask the benchmark to freeze the arm on empty-queue steps (``hold_robot``).
        action_dim: Leading action dimensions kept.
        record_steps: Write per-step queue rows (requests, merges, underflow) into the run's recording.
    """

    supports_rtc = False

    def __init__(
        self,
        *,
        control: Control = "async",
        chunk_size: int = 4,
        latency_s: float = 0.0,
        threshold: float = 0.5,
        old_weight: float = 0.3,
        empty_action: EmptyAction | None = None,
        hold_on_underflow: bool = True,
        action_dim: int = 7,
        record_steps: bool = True,
        max_rows: int | None = None,
    ) -> None:
        if control not in ("sync", "async", "rtc"):
            raise ValueError(f"control must be sync, async or rtc, got {control!r}")
        if chunk_size < 1 or not (math.isfinite(latency_s) and latency_s >= 0) or not 0 <= threshold <= 1:
            raise ValueError("need chunk_size >= 1, a finite latency_s >= 0 and 0 <= threshold <= 1")
        if empty_action not in (None, "zero", "repeat_last"):
            raise ValueError(f"empty_action must be zero or repeat_last, got {empty_action!r}")
        super().__init__(backlog=1, max_rows=max_rows)
        self.control, self.chunk_size, self.latency_s = control, chunk_size, float(latency_s)
        self.threshold, self.old_weight = threshold, old_weight
        self.empty_action: EmptyAction = empty_action or ("zero" if control == "sync" else "repeat_last")
        self.hold_on_underflow, self.action_dim, self.record_steps = hold_on_underflow, action_dim, record_steps
        self._recorders: dict[int, StepRecorder] = {}

    def predict_chunk(
        self,
        obs: Observation,
        row: Row,
        *,
        prev_chunk_left_over: np.ndarray | None = None,
        inference_delay_steps: int | None = None,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """A ``[T, A]`` action chunk for one observation.  Blocking, on the model thread."""
        raise NotImplementedError(f"{type(self).__name__} must override predict_chunk()")

    def reset_episodes(self, rows: Rows) -> dict[int, Exception] | None:
        failed: dict[int, Exception] = {}
        for i, (rid, episode) in enumerate(zip(rows.ids.tolist(), rows.episodes)):
            if episode.mode != "sync":
                failed[i] = ValueError("simulated latency needs a sync (sim-time) episode")
            elif self.control == "rtc" and not self.supports_rtc:
                failed[i] = ValueError(f"{type(self).__name__} has no RTC conditioning (supports_rtc is False)")
            elif self.record_steps and episode.recording_db_path:
                self._recorders[rid] = StepRecorder(episode.recording_db_path, episode.session_id, episode.episode_id)
        return failed

    def _chunk(self, out: np.ndarray | dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
        actions, original = (out["actions"], out.get("original_actions")) if isinstance(out, dict) else (out, None)
        actions = np.asarray(actions, np.float32)
        actions = actions.reshape(1, -1) if actions.ndim == 1 else actions
        if len(actions) < self.chunk_size:
            raise ValueError(f"the model returned {len(actions)} actions, fewer than chunk_size {self.chunk_size}")
        if original is not None:
            original = np.asarray(original, np.float32)
            original = (original.reshape(1, -1) if original.ndim == 1 else original)[: self.chunk_size]
        return actions[: self.chunk_size, : self.action_dim], original

    async def run(self, ep: EpisodeContext) -> None:
        if ep.step_dt is None:
            raise RuntimeError("step_dt unknown: the benchmark declares none and the server sets none")
        delay = math.ceil(self.latency_s * (1.0 / ep.step_dt))  # the authors' ceil(latency * control_freq)
        if self.control == "rtc" and delay >= self.chunk_size:
            raise ValueError(
                f"RTC drops the first {delay} actions of each chunk: chunk_size {self.chunk_size} is too short"
            )
        trigger = 0 if self.control == "sync" else math.ceil(self.threshold * self.chunk_size)
        queue = ChunkQueue(self.action_dim)
        pending: _Request | None = None
        recorder = self._recorders.get(ep.row_id)

        async def infer(req: _Request, obs: Observation, row: Row) -> None:
            kwargs: dict[str, Any] = {}
            if self.control == "rtc":
                kwargs = {"prev_chunk_left_over": req.left_over, "inference_delay_steps": req.available - req.step}
            req.chunk, req.original = self._chunk(
                await ep.call(functools.partial(self.predict_chunk, obs, row, **kwargs))
            )
            req.done.set()

        async for request in ep.observations():
            step = request.row.step
            log: dict[str, Any] = {"step": step, "queue_before": len(queue)}
            wait_s = 0.0
            if pending is not None and step >= pending.available:  # usable now: merge before acting
                await pending.done.wait()
                assert pending.chunk is not None
                drop = queue.dequeued - pending.dequeued
                if self.control == "rtc":
                    log.update(queue.replace(pending.chunk, pending.available - pending.step, pending.original))
                else:
                    log.update(queue.merge_weighted(pending.chunk, drop, self.old_weight, pending.original))
                log["merged_request"] = pending.step
                pending = None
            if pending is None and len(queue) <= trigger:
                available = step if self.control == "sync" else step + delay
                pending = _Request(step, available, queue.dequeued, queue.left_over())
                ep.start_soon(infer, pending, request.obs, request.row)
                log["requested"] = True
                if available <= step:  # sync, or an async latency under one step: before this step's action
                    await pending.done.wait()
                    assert pending.chunk is not None
                    if self.control == "rtc":
                        log.update(queue.replace(pending.chunk, 0, pending.original))
                    elif self.control == "async":
                        log.update(queue.merge_weighted(pending.chunk, 0, self.old_weight, pending.original))
                    else:
                        queue.append(pending.chunk, pending.original)
                        wait_s = self.latency_s
                    pending = None
            action, underflow = queue.pop(self.empty_action)
            reply: dict[str, Any] = {"actions": action}
            if underflow and self.hold_on_underflow:
                reply["hold_robot"] = True
            if wait_s:
                reply["wait_s"] = wait_s
            log.update(underflow=underflow, queue_after=len(queue))
            if recorder is not None:
                recorder.record(log)
            await request.reply(reply)

    async def on_episode_end(self, rows: Rows, results: list[EpisodeResult]) -> None:
        recorders = [r for rid in rows.ids.tolist() if (r := self._recorders.pop(rid, None)) is not None]
        await super().on_episode_end(rows, results)
        for recorder in recorders:  # SQLite I/O off the model thread
            try:
                await anyio.to_thread.run_sync(recorder.close)
            except Exception:
                logger.exception("server step rows were not saved")
