"""ChunkControlServer: sync hold, async queue and RTC schedules under a frozen latency, through a sync runner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vla_eval.benchmarks.base import StepResult
from vla_eval.connection import Connection
from vla_eval.model_servers.chunk_control import ChunkControlServer, ChunkQueue
from vla_eval.runners.sync_runner import SyncEpisodeRunner

from tests.conftest import StubBenchmark, running


class Chunker(ChunkControlServer):
    """Chunk from observation ``s``: action ``i`` is ``s * 100 + i`` in every dimension; RTC calls are logged."""

    supports_rtc = True

    def __init__(self, **kw: Any) -> None:
        super().__init__(action_dim=2, record_steps=False, **kw)
        self.rtc_calls: list[tuple[int, list[float], int | None]] = []

    def predict_chunk(self, obs, row, *, prev_chunk_left_over=None, inference_delay_steps=None):
        step = int(obs["step"])
        if self.control == "rtc":
            assert prev_chunk_left_over is not None
            self.rtc_calls.append((step, prev_chunk_left_over[:, 0].tolist(), inference_delay_steps))
        return step * 100 + np.arange(10, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32)


class Recorder(StubBenchmark):
    """Sends its step index, records every action; never done."""

    step_dt = 0.05

    def __init__(self) -> None:
        super().__init__(done_at_step=10**6, num_tasks=1)
        self.actions: list[dict[str, Any]] = []

    def step(self, action: dict[str, Any]) -> StepResult:
        self.actions.append(action)
        return super().step(action)

    def make_obs(self, raw_obs: Any, task: dict[str, Any]) -> dict[str, Any]:
        return {"step": np.int64(self._step_count)}


async def _run(server: ChunkControlServer, port: int, steps: int) -> list[tuple[float, bool, float]]:
    bench = Recorder()
    async with running(server, port) as url, Connection(url) as conn:
        await SyncEpisodeRunner().run_episode(bench, {"name": "t"}, conn, max_steps=steps)
    return [
        (
            round(float(np.asarray(a["actions"]).reshape(-1)[0]), 4),
            bool(a.get("hold_robot", False)),
            float(a.get("wait_s", 0.0)),
        )
        for a in bench.actions
    ]


def test_merge_drops_the_executed_prefix_blends_the_overlap_and_appends_the_rest():
    q = ChunkQueue(1)
    q.append(np.arange(6, dtype=np.float32)[:, None])
    for _ in range(5):
        q.pop("repeat_last")
    stats = q.merge_weighted(500 + np.arange(6, dtype=np.float32)[:, None], drop=2)
    assert stats == {"dropped": 2, "overlap": 1, "appended": 3}
    assert [round(float(a[0]), 4) for a in q.actions] == [round(0.3 * 5 + 0.7 * 502, 4), 503, 504, 505]
    assert all(a.dtype == np.float32 for a in q.actions)


def test_an_empty_queue_plays_zero_or_the_last_action_and_counts_startup_apart_from_steady():
    q = ChunkQueue(1)
    assert q.pop("repeat_last") == (np.zeros(1, np.float32), True)
    q.append(np.array([[7.0]], np.float32))
    assert float(q.pop("repeat_last")[0][0]) == 7.0
    assert float(q.pop("repeat_last")[0][0]) == 7.0
    assert float(q.pop("zero")[0][0]) == 0.0
    assert q.underflow == {"startup": 1, "steady": 2} and q.dequeued == 1


@pytest.mark.anyio
async def test_async_k4_at_60ms_requests_every_two_steps_after_a_two_step_start(free_port):
    """K=4, D=ceil(0.06 * 20)=2, trigger ceil(0.5 * 4)=2: requests at 0, 4, 6, 8, ...; held arm at steps 0-1 only."""
    got = await _run(Chunker(control="async", chunk_size=4, latency_s=0.06029443149964209), free_port, 12)
    assert got == [
        (0.0, True, 0.0),
        (0.0, True, 0.0),
        (0.0, False, 0.0),
        (1.0, False, 0.0),
        (2.0, False, 0.0),
        (3.0, False, 0.0),
        (402.0, False, 0.0),  # chunk 4 lands at 6 with its first two actions already played by chunk 0
        (403.0, False, 0.0),
        (602.0, False, 0.0),
        (603.0, False, 0.0),
        (802.0, False, 0.0),
        (803.0, False, 0.0),
    ]


@pytest.mark.anyio
async def test_async_blends_the_overlap_when_the_request_leaves_actions_queued(free_port):
    got = await _run(Chunker(control="async", chunk_size=6, latency_s=0.06), free_port, 10)
    assert [a for a, _, _ in got] == [0, 0, 0, 1, 2, 3, 4, round(0.3 * 5 + 0.7 * 502, 4), 503, 504]


@pytest.mark.anyio
async def test_sync_holds_the_world_for_the_exact_latency_before_each_chunk(free_port):
    got = await _run(Chunker(control="sync", chunk_size=4, latency_s=0.147199), free_port, 9)
    assert got == [
        (0.0, False, 0.147199),
        (1.0, False, 0.0),
        (2.0, False, 0.0),
        (3.0, False, 0.0),
        (400.0, False, 0.147199),
        (401.0, False, 0.0),
        (402.0, False, 0.0),
        (403.0, False, 0.0),
        (800.0, False, 0.147199),
    ]


@pytest.mark.anyio
async def test_rtc_conditions_on_the_left_over_and_replaces_the_queue_after_the_delay(free_port):
    server = Chunker(control="rtc", chunk_size=4, latency_s=0.06)
    got = await _run(server, free_port, 8)
    assert [a for a, _, _ in got] == [0, 0, 2, 3, 202, 203, 402, 403]  # each chunk loses its first D=2 actions
    assert server.rtc_calls[:2] == [(0, [], 2), (2, [2.0, 3.0], 2)]


@pytest.mark.anyio
async def test_zero_latency_async_uses_the_chunk_on_its_own_step(free_port):
    got = await _run(Chunker(control="async", chunk_size=4, latency_s=0.0), free_port, 4)
    assert [a for a, _, _ in got] == [0, 1, round(0.3 * 2 + 0.7 * 200, 4), round(0.3 * 3 + 0.7 * 201, 4)]


@pytest.mark.anyio
async def test_rtc_without_conditioning_fails_the_start(free_port):
    class Plain(Chunker):
        supports_rtc = False

    with pytest.raises(Exception, match="RTC"):
        await _run(Plain(control="rtc", chunk_size=4, latency_s=0.06), free_port, 2)


@pytest.mark.anyio
async def test_rtc_whose_delay_covers_the_chunk_fails_instead_of_never_acting(free_port):
    with pytest.raises(Exception, match="chunk_size 2 is too short"):
        await _run(Chunker(control="rtc", chunk_size=2, latency_s=0.06), free_port, 2)
