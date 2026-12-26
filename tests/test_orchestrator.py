"""Orchestrator integration, recording, and error handling."""

from __future__ import annotations

from pathlib import Path
import asyncio

import json
import logging
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest
import websockets.exceptions

from vla_eval.orchestrator import Orchestrator, _merge_observation_params, _shard_work_items

from tests.conftest import BrokenTracker, RecordingTracker, StubBenchmark


class StepRecordingStub(StubBenchmark):
    """StubBenchmark that pushes one step row per env step."""

    def step(self, action):
        res = super().step(action)
        self._recorder.record_step(reward=float(self._step_count))
        return res


class ExplicitObservationBenchmark:
    """Constructor exposing negotiated settings explicitly."""

    def __init__(self, *, seed: int = 7, send_state: bool = False, send_wrist_image: bool = False) -> None:
        self.seed = seed
        self.send_state = send_state
        self.send_wrist_image = send_wrist_image


class WrapperObservationBenchmark(ExplicitObservationBenchmark):
    """Subclass forwarding ``**kwargs`` to its parent, like LIBERO-Plus/Pro/Mem."""

    def __init__(self, *, category: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.category = category


def test_observation_params_forwarded_through_wrapper_kwargs() -> None:
    """Negotiated inputs reach parameters that only the parent constructor names."""
    merged = _merge_observation_params(
        WrapperObservationBenchmark,
        {"category": "spatial"},
        {"send_state": True, "send_wrist_image": True},
    )

    assert merged == {"category": "spatial", "send_state": True, "send_wrist_image": True}
    benchmark = WrapperObservationBenchmark(**merged)
    assert benchmark.send_state is True
    assert benchmark.send_wrist_image is True


def test_wrapper_kwargs_do_not_admit_unknown_params(caplog) -> None:
    """``**kwargs`` is not a blank cheque: keys no class in the MRO names are dropped."""
    with caplog.at_level(logging.WARNING, logger="vla_eval.orchestrator"):
        merged = _merge_observation_params(
            WrapperObservationBenchmark,
            {},
            {"send_state": True, "max_episode_steps": 300},
        )

    assert merged == {"send_state": True}
    WrapperObservationBenchmark(**merged)
    assert any("max_episode_steps" in record.getMessage() for record in caplog.records)


def test_configured_observation_params_take_precedence() -> None:
    """An explicit benchmark config must override server negotiation."""
    merged = _merge_observation_params(
        ExplicitObservationBenchmark,
        {"send_state": False},
        {"send_state": True},
    )

    assert merged == {"send_state": False}


def test_unforwardable_observation_params_warn(caplog) -> None:
    """Unsupported negotiated inputs are visible before benchmark construction."""
    with caplog.at_level(logging.WARNING, logger="vla_eval.orchestrator"):
        merged = _merge_observation_params(ExplicitObservationBenchmark, {}, {"quat_no_antipodal": True})

    assert merged == {}
    assert any(
        record.levelname == "WARNING" and "quat_no_antipodal" in record.getMessage() for record in caplog.records
    )


def test_shard_work_items_mixes_episode_indices_and_stays_task_sorted() -> None:
    """num_shards == episodes_per_task used to give shard k only episode k of every task."""
    tasks, eps, shards = 10, 50, 50
    items = [(t, {"name": f"t{t}"}, e) for t in range(tasks) for e in range(eps)]
    slices = [_shard_work_items(items, shards, k) for k in range(shards)]

    assert sorted(w for s in slices for w in s) == sorted(items)
    assert all(len(s) == tasks * eps // shards for s in slices)
    assert all(len({e for _, _, e in s}) > 1 for s in slices)
    assert all([t for t, _, _ in s] == sorted(t for t, _, _ in s) for s in slices)
    assert _shard_work_items(items, shards, 3) == slices[3]


@pytest.mark.anyio
async def test_orchestrator_runs_to_completion(echo_server, tmp_path):
    """Echo server + stub benchmark → orchestrator returns a complete result."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "stub_test",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 3, "num_tasks": 2},
            }
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StubBenchmark,
    ):
        orchestrator = Orchestrator(config, no_save=True)
        results = await orchestrator.run()

    assert len(results) == 1
    result = results[0]
    assert result.get("mean_success") == pytest.approx(1.0)
    assert len(result["tasks"]) == 2
    assert "partial" not in result
    assert list(tmp_path.glob("*.sqlite")) == []


@pytest.mark.anyio
@pytest.mark.parametrize("no_save", [False, True])
async def test_orchestrator_returns_partial_on_server_death(tmp_path, no_save):
    """Connection failure mid-run → return value carries partial=True."""

    call_count = 0

    class FlakyConnection:
        def __init__(self, url, **kwargs):
            self.url = url
            self.server_info = {}

        async def connect(self, **kwargs):
            pass

        async def close(self):
            pass

        async def start_episode(self, cfg):
            pass

        async def end_episode(self, result):
            pass

        async def act(self, obs):
            nonlocal call_count
            call_count += 1
            if call_count >= 10:
                raise websockets.exceptions.ConnectionClosed(None, None)
            return {"actions": np.ones(7, dtype=np.float32)}

        async def reconnect(self):
            raise ConnectionError("Server unreachable after retries")

    config = {
        "server": {"url": "ws://fake:9999"},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "partial_test",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 3, "num_tasks": 5},
            }
        ],
    }

    with (
        patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StubBenchmark,
        ),
        patch(
            "vla_eval.orchestrator.Connection",
            FlakyConnection,
        ),
    ):
        orchestrator = Orchestrator(config, no_save=no_save)
        results = await orchestrator.run()

    assert len(results) == 1
    assert results[0].get("partial") is True
    total_episodes = sum(len(t["episodes"]) for t in results[0]["tasks"])
    assert total_episodes == 4
    if not no_save:
        from vla_eval.results.export import export_eval

        exported = export_eval(tmp_path, orchestrator.eval_id)[0]
        assert exported["partial"] is True
        assert exported["num_episodes_total"] == total_episodes


@pytest.mark.anyio
async def test_orchestrator_sharding_splits_work(echo_server, tmp_path):
    """Sharded runs produce disjoint subsets that cover all episodes."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "shard_test",
                "episodes_per_task": 3,
                "max_steps": 50,
                "params": {"done_at_step": 2, "num_tasks": 2},
            }
        ],
    }

    all_episode_keys: list[tuple[str, int]] = []
    for shard_id in range(3):
        with patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StubBenchmark,
        ):
            orch = Orchestrator(config, shard_id=shard_id, num_shards=3, no_save=True)
            results = await orch.run()

        for task_result in results[0]["tasks"]:
            for ep in task_result["episodes"]:
                all_episode_keys.append((task_result["task"], ep["episode_id"]))

    assert len(all_episode_keys) == 6
    assert len(set(all_episode_keys)) == 6


@pytest.mark.anyio
async def test_orchestrator_shards_share_a_work_queue(echo_server, tmp_path):
    """Concurrent shards with a recording DB take episodes from one queue: every episode runs exactly once."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "queue_test",
                "episodes_per_task": 3,
                "max_steps": 50,
                "params": {"done_at_step": 2, "num_tasks": 2},
            }
        ],
    }
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        runs = [Orchestrator(config, shard_id=i, num_shards=3, eval_id="ev-q", no_save=False) for i in range(3)]
        results = await asyncio.gather(*(orch.run() for orch in runs))
    keys = [(t["task"], ep["episode_id"]) for r in results for t in r[0]["tasks"] for ep in t["episodes"]]
    assert sorted(keys) == sorted({(f"task_{t}", e) for t in range(2) for e in range(3)})


class TaskRecordingStub(StubBenchmark):
    """StubBenchmark keeping every task it was reset with."""

    seen: list[dict] = []

    def reset(self, task):
        TaskRecordingStub.seen.append(dict(task))
        return super().reset(task)


@pytest.mark.anyio
@pytest.mark.parametrize("no_save", [True, False], ids=["static_split", "shared_queue"])
async def test_sharded_tasks_carry_shard_keys(echo_server, tmp_path, no_save):
    """A sharded run's tasks name the shard next to ``episode_idx``; an unsharded run's do not."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "shard_keys",
                "episodes_per_task": 2,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 2},
            }
        ],
    }
    seen: dict[int | None, list[dict]] = {}
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        for shard_id, num_shards in [(None, None), (0, 2), (1, 2)]:
            TaskRecordingStub.seen = []
            orch = Orchestrator(config, shard_id=shard_id, num_shards=num_shards, eval_id="ev-k", no_save=no_save)
            await orch.run()
            seen[shard_id] = TaskRecordingStub.seen

    assert seen[None] and all("shard_id" not in t and "num_shards" not in t for t in seen[None])
    ran = sorted((t["name"], t["episode_idx"]) for t in seen[0] + seen[1])
    assert ran == [(f"task_{i}", e) for i in range(2) for e in range(2)]
    assert all(t["shard_id"] == s and t["num_shards"] == 2 for s in (0, 1) for t in seen[s])


@pytest.mark.anyio
async def test_orchestrator_records_by_default_without_recording_block(echo_server, tmp_path):
    """Absent ``recording:`` still records episode results + step rows, with video off."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "sqlite_test",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 2, "num_tasks": 1},
            }
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StepRecordingStub,
    ):
        orch = Orchestrator(config, eval_id="ev-test", no_save=False)
        await orch.run()

    db_path = tmp_path / "recording-ev-test.sqlite"
    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    eval_count = conn.execute("SELECT COUNT(*) FROM eval_metadata").fetchone()[0]
    episode_count = conn.execute("SELECT COUNT(*) FROM episode_results").fetchone()[0]
    step_count = conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0]
    jsonl_path = conn.execute("SELECT jsonl_path FROM episode_results").fetchone()[0]
    conn.close()

    assert eval_count == 1
    assert episode_count == 1
    assert step_count == 2
    assert jsonl_path == "episodes/sqlite_test/task0000_ep0000_success.jsonl"
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.anyio
async def test_orchestrator_persists_runner_rt_metrics(echo_server, tmp_path):
    """``rt_metrics`` a runner reports (the live runner does) survive recording and export."""
    from vla_eval.runners.sync_runner import SyncEpisodeRunner

    rt = {"stale_action_ratio": 0.5, "effective_control_hz": 10.0}
    original = SyncEpisodeRunner.run_episode

    async def with_rt_metrics(self, *args, **kwargs):
        result = await original(self, *args, **kwargs)
        return {**result, "rt_metrics": rt}

    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "rt_test",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 2, "num_tasks": 1},
            }
        ],
    }
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StepRecordingStub):
        with patch.object(SyncEpisodeRunner, "run_episode", with_rt_metrics):
            await Orchestrator(config, eval_id="ev-rt", no_save=False).run()

    from vla_eval.results.export import export_db

    (aggregate,) = export_db(tmp_path / "recording-ev-rt.sqlite", tmp_path / "export")
    (episode,) = aggregate["tasks"][0]["episodes"]
    assert episode["rt_metrics"] == rt
    assert "rt_metrics" not in episode["metrics"]


@pytest.mark.anyio
async def test_orchestrator_records_steps_from_yaml_recording_block(echo_server, tmp_path):
    """A partial ``recording:`` block overrides paths while inheriting row defaults."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "rec_test",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 3, "num_tasks": 1},
                "recording": {
                    "output_dir": str(tmp_path / "episodes"),
                    "filename_stem": "{name}_ep{episode_idx:04d}_{status}",
                },
            }
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StepRecordingStub,
    ):
        orch = Orchestrator(config, eval_id="ev-rec", no_save=False)
        await orch.run()

    db = tmp_path / "recording-ev-rec.sqlite"
    assert db.exists()
    conn = sqlite3.connect(str(db))
    # Steps recorded via the orchestrator-built recorder.
    step_count = conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0]
    episode_count = conn.execute("SELECT COUNT(*) FROM episode_results").fetchone()[0]
    # jsonl_path uses the template configured in YAML.
    jsonl_path = conn.execute("SELECT jsonl_path FROM episode_results").fetchone()[0]
    conn.close()
    assert step_count == 3  # done_at_step=3 → 3 steps recorded
    assert episode_count == 1
    assert jsonl_path == "episodes/task_0_ep0000_success.jsonl"


@pytest.mark.anyio
async def test_orchestrator_recording_block_overrides_default_step_recording(echo_server, tmp_path):
    """``recording.record_step: false`` disables step rows but keeps episode results."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "default_rec",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
            },
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "no_steps",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
                "recording": {"record_step": False},
            },
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StepRecordingStub,
    ):
        orch = Orchestrator(config, eval_id="ev-mixed", no_save=False)
        await orch.run()

    db = tmp_path / "recording-ev-mixed.sqlite"
    assert db.exists()
    conn = sqlite3.connect(str(db))
    eval_rows = list(conn.execute("SELECT eval_id, safe_name FROM eval_metadata"))
    episode_rows = list(conn.execute("SELECT eval_id, task_name FROM episode_results"))
    step_count = conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0]
    conn.close()
    assert eval_rows == [("ev-mixed-default_rec", "default_rec"), ("ev-mixed-no_steps", "no_steps")]
    assert episode_rows == [("ev-mixed-default_rec", "task_0"), ("ev-mixed-no_steps", "task_0")]
    assert step_count == 1


@pytest.mark.anyio
async def test_orchestrator_default_recording_paths_do_not_collide_across_benchmarks(echo_server, tmp_path):
    """Default recording paths must include the benchmark identity.

    Several official configs contain many benchmark entries whose tasks reuse
    the same ``name``. A default filename based only on task name would make
    merge write multiple episodes to the same JSONL path.
    """
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "bench_a",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
            },
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "bench_b",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
            },
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StepRecordingStub,
    ):
        orch = Orchestrator(config, eval_id="ev-paths", no_save=False)
        await orch.run()

    db = tmp_path / "recording-ev-paths.sqlite"
    conn = sqlite3.connect(str(db))
    rows = list(conn.execute("SELECT eval_id, jsonl_path, context FROM episode_results ORDER BY eval_id"))
    conn.close()

    assert [row[0] for row in rows] == ["ev-paths-bench_a", "ev-paths-bench_b"]
    paths = [row[1] for row in rows]
    assert len(paths) == len(set(paths))
    assert paths == [
        "episodes/bench_a/task0000_ep0000_success.jsonl",
        "episodes/bench_b/task0000_ep0000_success.jsonl",
    ]

    contexts = [json.loads(row[2]) for row in rows]
    assert all(context["name"] == "task_0" for context in contexts)
    assert all(
        "task_safe_name" not in context
        and "benchmark_safe_name" not in context
        and isinstance(context["task_idx"], int)
        and "episode_id" not in context
        for context in contexts
    )


@pytest.mark.anyio
async def test_orchestrator_default_recording_paths_are_stable_across_shards(echo_server, tmp_path):
    """Task indices are assigned before shard filtering, so shard paths are globally stable."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "sharded_rec",
                "episodes_per_task": 3,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 2},
            }
        ],
    }

    for shard_id in range(2):
        with patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StepRecordingStub,
        ):
            orch = Orchestrator(config, shard_id=shard_id, num_shards=2, eval_id="ev-shards", no_save=False)
            await orch.run()

    db = tmp_path / "recording-ev-shards.sqlite"
    conn = sqlite3.connect(str(db))
    paths = [row[0] for row in conn.execute("SELECT jsonl_path FROM episode_results ORDER BY jsonl_path")]
    step_count = conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0]
    conn.close()

    assert paths == [
        "episodes/sharded_rec/task0000_ep0000_success.jsonl",
        "episodes/sharded_rec/task0000_ep0001_success.jsonl",
        "episodes/sharded_rec/task0000_ep0002_success.jsonl",
        "episodes/sharded_rec/task0001_ep0000_success.jsonl",
        "episodes/sharded_rec/task0001_ep0001_success.jsonl",
        "episodes/sharded_rec/task0001_ep0002_success.jsonl",
    ]
    assert step_count == 6


@pytest.mark.anyio
async def test_orchestrator_default_recording_paths_use_raw_episode_id_in_throughput_mode(echo_server, tmp_path):
    """Filenames use raw run episodes even when throughput mode wraps benchmark episode_idx."""

    class ThroughputStub(StepRecordingStub):
        def get_metadata(self) -> dict:
            return {"max_steps": 50, "max_episodes_per_task": 1}

    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "throughput_rec",
                "episodes_per_task": 2,
                "max_steps": 50,
                "throughput_mode": True,
                "params": {"done_at_step": 1, "num_tasks": 1},
            }
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=ThroughputStub,
    ):
        orch = Orchestrator(config, eval_id="ev-throughput", no_save=False)
        await orch.run()

    db = tmp_path / "recording-ev-throughput.sqlite"
    conn = sqlite3.connect(str(db))
    rows = list(conn.execute("SELECT episode_id, jsonl_path, context FROM episode_results ORDER BY episode_id"))
    conn.close()

    assert [(row[0], row[1]) for row in rows] == [
        (0, "episodes/throughput_rec/task0000_ep0000_success.jsonl"),
        (1, "episodes/throughput_rec/task0000_ep0001_success.jsonl"),
    ]
    assert [json.loads(row[2])["episode_idx"] for row in rows] == [0, 0]


@pytest.mark.anyio
async def test_orchestrator_no_save_disables_recording_block(echo_server, tmp_path):
    """``--no-save`` wins even when a benchmark overrides recording."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "rec_disabled",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
                "recording": {"record_video": False, "record_step": True},
            }
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StubBenchmark,
    ):
        orch = Orchestrator(config, eval_id="ev-nosave", no_save=True)
        await orch.run()

    assert not (tmp_path / "recording-ev-nosave.sqlite").exists()


@pytest.mark.anyio
async def test_orchestrator_fires_tracker_lifecycle_on_success(echo_server, tmp_path):
    """A clean run drives eval_begin → benchmark_begin → episode_end(success)*
    → benchmark_end → eval_end → close."""
    tracker = RecordingTracker()
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "tracking": {"report_to": "wandb"},  # value is irrelevant; we patch the factory
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "ok",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 2, "num_tasks": 2},
            }
        ],
    }

    with (
        patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StubBenchmark,
        ),
        patch("vla_eval.orchestrator.get_reporting_trackers", return_value=[tracker]),
    ):
        orch = Orchestrator(config, no_save=True)
        await orch.run()

    hooks = [c[0] for c in tracker.calls]
    assert hooks[0] == "on_eval_begin"
    assert hooks[1] == "on_benchmark_begin"
    # on_episode_end args: (bench_name, task_name, ep_dict, status) — status at index 3
    episode_calls = [c for c in tracker.calls if c[0] == "on_episode_end"]
    assert len(episode_calls) == 2
    assert all(c[1][3] == "success" for c in episode_calls), f"expected all success, got {episode_calls}"
    assert "on_benchmark_end" in hooks
    assert hooks[-2] == "on_eval_end"
    assert hooks[-1] == "close"


@pytest.mark.anyio
async def test_orchestrator_tracker_sees_error_status(tmp_path):
    """Server-death path: tracker must receive on_episode_end with status='error'
    so the wandb timeline reflects failed episodes, matching Recording's coverage."""

    class DyingConnection:
        def __init__(self, url, **kwargs):
            self.url = url
            self.server_info = {}

        async def connect(self, **kwargs):
            pass

        async def close(self):
            pass

        async def start_episode(self, cfg):
            pass

        async def end_episode(self, result):
            pass

        async def act(self, obs):
            raise websockets.exceptions.ConnectionClosed(None, None)

        async def reconnect(self):
            raise ConnectionError("server gone")

    tracker = RecordingTracker()
    config = {
        "server": {"url": "ws://fake:0"},
        "output_dir": str(tmp_path),
        "tracking": {"report_to": "wandb"},
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "err",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
            }
        ],
    }

    with (
        patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StubBenchmark,
        ),
        patch("vla_eval.orchestrator.Connection", DyingConnection),
        patch("vla_eval.orchestrator.get_reporting_trackers", return_value=[tracker]),
    ):
        orch = Orchestrator(config, no_save=True)
        await orch.run()

    # on_episode_end args at index 3 = status; reconnect path must produce status="error"
    error_episodes = [c for c in tracker.calls if c[0] == "on_episode_end" and c[1][3] == "error"]
    assert error_episodes, f"expected at least one status='error', got {tracker.calls}"


@pytest.mark.anyio
async def test_orchestrator_sharded_skips_live_hooks(echo_server, tmp_path):
    """Under sharding, the orchestrator must instantiate trackers (config errors
    fail fast on every shard) but skip live + eval-end hooks — merge owns those."""
    tracker = RecordingTracker()
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "tracking": {"report_to": "wandb"},
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "shard",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 2},
            }
        ],
    }

    with (
        patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StubBenchmark,
        ),
        patch("vla_eval.orchestrator.get_reporting_trackers", return_value=[tracker]),
    ):
        orch = Orchestrator(config, shard_id=0, num_shards=2, no_save=True)
        await orch.run()

    assert tracker.calls == [], f"sharded mode should fire no live hooks; got {tracker.calls}"


@pytest.mark.anyio
async def test_orchestrator_isolates_broken_tracker(echo_server, tmp_path):
    """A backend that raises on every hook must not abort the eval."""
    good = RecordingTracker()
    bad = BrokenTracker()
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "tracking": {"report_to": ["wandb", "trackio"]},
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "robust",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
            }
        ],
    }

    with (
        patch(
            "vla_eval.orchestrator.resolve_import_string",
            return_value=StubBenchmark,
        ),
        patch("vla_eval.orchestrator.get_reporting_trackers", return_value=[bad, good]),
    ):
        orch = Orchestrator(config, no_save=True)
        results = await orch.run()

    assert len(results) == 1, "eval should have completed despite the broken backend"
    assert any(c[0] == "on_episode_end" for c in good.calls), "good tracker should still have fired"


@pytest.mark.anyio
async def test_orchestrator_fails_fast_on_bad_filename_template(echo_server, tmp_path):
    """A ``filename_stem`` that references a key the task dict doesn't have must
    fail at startup, not at the end of the first episode."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "bad_template",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
                "recording": {
                    "output_dir": str(tmp_path / "episodes"),
                    "filename_stem": "{does_not_exist}_{status}",
                    "record_video": False,
                },
            }
        ],
    }

    with patch(
        "vla_eval.orchestrator.resolve_import_string",
        return_value=StubBenchmark,
    ):
        orch = Orchestrator(config, eval_id="ev-bad", no_save=False)
        with pytest.raises(ValueError, match="filename_stem"):
            await orch.run()


class BrokenAtReset(StubBenchmark):
    """Every episode fails before its first step, as on a shard whose GPU is unusable."""

    def reset(self, task):
        raise RuntimeError("Failed to find a supported physical device")


class BrokenAfterOne(StubBenchmark):
    """The first episode works, every later reset fails: the shard proved healthy once, so it keeps going."""

    calls = 0

    def reset(self, task):
        BrokenAfterOne.calls += 1
        if BrokenAfterOne.calls > 1:
            raise RuntimeError("renderer gone")
        return super().reset(task)


def _config(echo_server, tmp_path, name, episodes=3):
    entry = {"benchmark": "tests.conftest:StubBenchmark", "episodes_per_task": episodes, "max_steps": 50, "params": {}}
    return {"server": {"url": echo_server}, "output_dir": str(tmp_path), "benchmarks": [{**entry, "name": name}]}


@pytest.mark.anyio
async def test_error_scores_reach_live_and_exported_aggregates(echo_server, tmp_path, capsys):
    from vla_eval.benchmarks.calvin.benchmark import CALVINBenchmark
    from vla_eval.results.export import export_db, print_export_summary

    calvin = CALVINBenchmark()

    class Chain(StubBenchmark):
        def get_metric_keys(self):
            return calvin.get_metric_keys()

        def get_error_metrics(self):
            return calvin.get_error_metrics()

        def reset(self, task):
            if task["episode_idx"] == 3:
                raise TimeoutError()
            return super().reset(task)

        def get_step_result(self, step_result):
            completed = [5, 3, 2][self._task["episode_idx"]]
            return {"success": completed == 5, "completed_subtasks": completed}

    config = _config(echo_server, tmp_path, "chain", episodes=4)
    config["benchmarks"][0]["params"] = {"num_tasks": 1}
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=Chain):
        (live,) = await Orchestrator(config, eval_id="chain", no_save=False).run()
    (exported,) = export_db(tmp_path / "recording-chain.sqlite", tmp_path)
    print_export_summary([exported])
    assert capsys.readouterr().out.count("Harness errors in 1/4 episodes (25.0%)") == 2
    for result in (live, exported):
        assert result["error_counts"] == {"timeout": 1}
        assert result["error_rate"] == 0.25
        (task,) = result["tasks"]
        assert task["episodes"][3]["metrics"] == {"success": False, "completed_subtasks": 0}
        for summary in (result, task):
            assert summary["mean_success"] == 0.25
            assert summary["mean_completed_subtasks"] == 2.5


@pytest.mark.anyio
async def test_unhealthy_shard_exits_and_its_errors_stand_by_default(echo_server, tmp_path):
    from vla_eval.orchestrator import UnhealthyShardError
    from vla_eval.results.export import export_db

    config = _config(echo_server, tmp_path, "u")
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=BrokenAtReset):
        with pytest.raises(UnhealthyShardError):
            await Orchestrator(config, shard_id=0, num_shards=2, eval_id="ev-u", no_save=False).run()
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        (healthy,) = await Orchestrator(config, shard_id=1, num_shards=2, eval_id="ev-u", no_save=False).run()
    assert sum(len(t["episodes"]) for t in healthy["tasks"]) == 3
    (aggregate,) = export_db(tmp_path / "recording-ev-u.sqlite", tmp_path)
    assert "partial" not in aggregate and aggregate["num_episodes_total"] == 6 and aggregate["num_errors"] == 3
    assert aggregate["error_counts"] == {"env_start": 3} and aggregate["error_rate"] == 0.5
    episodes = [ep for t in aggregate["tasks"] for ep in t["episodes"]]
    assert {ep.get("failure_reason") for ep in episodes} == {None, "env_start"}


@pytest.mark.anyio
async def test_requeue_unhealthy_hands_the_items_to_other_shards(echo_server, tmp_path):
    from vla_eval.orchestrator import UnhealthyShardError
    from vla_eval.results.export import export_db

    config = _config(echo_server, tmp_path, "r")
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=BrokenAtReset):
        with pytest.raises(UnhealthyShardError):
            orch = Orchestrator(
                config, shard_id=0, num_shards=2, eval_id="ev-r", no_save=False, requeue_unhealthy=True
            )
            await orch.run()
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        (healthy,) = await Orchestrator(config, shard_id=1, num_shards=2, eval_id="ev-r", no_save=False).run()
    assert sum(len(t["episodes"]) for t in healthy["tasks"]) == 6
    (aggregate,) = export_db(tmp_path / "recording-ev-r.sqlite", tmp_path)
    assert "partial" not in aggregate and aggregate["num_episodes_total"] == 6 and aggregate["num_errors"] == 0


@pytest.mark.anyio
async def test_a_shard_with_one_success_is_never_unhealthy(echo_server, tmp_path):
    BrokenAfterOne.calls = 0
    config = _config(echo_server, tmp_path, "h", episodes=6)
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=BrokenAfterOne):
        (result,) = await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-h", no_save=False).run()
    assert sum(len(t["episodes"]) for t in result["tasks"]) == 12 and result["num_errors"] == 11


@pytest.mark.anyio
async def test_unsharded_runs_never_exit_unhealthy(echo_server, tmp_path):
    config = _config(echo_server, tmp_path, "s", episodes=4)
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=BrokenAtReset):
        (result,) = await Orchestrator(config, eval_id="ev-s", no_save=False).run()
    assert result["num_errors"] == 8


class UnusableAfterOne(StubBenchmark):
    """The first episode works, then the environment is gone for good."""

    calls = 0
    hard_exit = True

    def reset(self, task):
        from vla_eval.runners.base import EnvUnusableError

        UnusableAfterOne.calls += 1
        if UnusableAfterOne.calls > 1:
            raise EnvUnusableError("simulator wedged")
        return super().reset(task)


class ResumeRecordingStub(StubBenchmark):
    resumed: list = []

    def resume(self, results):
        ResumeRecordingStub.resumed = results


@pytest.mark.anyio
async def test_an_unusable_env_exits_its_shard_and_a_rerun_finishes_the_queue(echo_server, tmp_path):
    from vla_eval.orchestrator import UnhealthyShardError
    from vla_eval.results.export import export_db

    UnusableAfterOne.calls = 0
    config = _config(echo_server, tmp_path, "x")
    # One success first: unlike the start-of-shard health check, an unusable env exits whatever ran before.
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=UnusableAfterOne):
        orch = Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-x", no_save=False)
        with pytest.raises(UnhealthyShardError, match="unusable"):
            await orch.run()
    assert orch.hard_exit
    db = sqlite3.connect(tmp_path / "recording-ev-x.sqlite")
    queue = db.execute("SELECT done, shard_id FROM work_queue ORDER BY item").fetchall()
    db.close()
    assert sorted(queue, key=str) == [(0, None)] * 5 + [(1, 0)]  # the failed item went back, unclaimed
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=ResumeRecordingStub):
        await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-x", no_save=False).run()
    # The first process's one completed episode, not its error.
    assert [(r["task_name"], r["episode_id"]) for r in ResumeRecordingStub.resumed] == [("task_0", 0)]
    (aggregate,) = export_db(tmp_path / "recording-ev-x.sqlite", tmp_path)
    assert "partial" not in aggregate and aggregate["num_episodes_total"] == 6 and aggregate["num_errors"] == 0


def test_episode_error_phases():
    from vla_eval.runners.base import EnvStepError, ModelActError, phase

    with pytest.raises(EnvStepError, match="ValueError: boom"):
        with phase(EnvStepError):
            raise ValueError("boom")
    with pytest.raises(TimeoutError):  # transport errors keep their own handling
        with phase(ModelActError):
            raise TimeoutError()


class SkipFirstResetStub(StubBenchmark):
    """The first reset does not count (an unstable initial state); every reset is logged."""

    resets: list = []

    def reset(self, task):
        from vla_eval.runners.base import EpisodeSkipped

        SkipFirstResetStub.resets.append(task["episode_idx"])
        if len(SkipFirstResetStub.resets) == 1:
            raise EpisodeSkipped("unstable", metrics={"layout_ids": [0]})
        return super().reset(task)


@pytest.mark.anyio
@pytest.mark.parametrize("shard", [{}, {"shard_id": 0, "num_shards": 1}], ids=["static", "queue"])
async def test_a_skipped_episode_runs_again_and_counts_once(echo_server, tmp_path, shard):
    SkipFirstResetStub.resets = []
    config = _config(echo_server, tmp_path, "k", episodes=2)
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=SkipFirstResetStub):
        (result,) = await Orchestrator(config, eval_id="ev-k", no_save=False, **shard).run()
    assert SkipFirstResetStub.resets == [0, 0, 1, 0, 1]  # two tasks of two episodes, task_0 ep0 twice
    assert [len(t["episodes"]) for t in result["tasks"]] == [2, 2] and result["num_errors"] == 0
    assert result["num_episodes_total"] == 4 and result["error_counts"] == {}


@pytest.mark.anyio
async def test_a_rerun_finishes_an_item_recorded_before_a_crash(echo_server, tmp_path):
    """A shard killed between recording an episode and finishing its queue item does not run it twice."""
    from vla_eval.recording import RecordingStore
    from vla_eval.results.export import export_db

    config = _config(echo_server, tmp_path, "c", episodes=2)
    finish = RecordingStore.finish

    def crash_once(self, eval_id, item):
        RecordingStore.finish = finish
        raise KeyboardInterrupt

    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        with patch.object(RecordingStore, "finish", crash_once), pytest.raises(KeyboardInterrupt):
            await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-c", no_save=False).run()
        await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-c", no_save=False).run()
    db = sqlite3.connect(tmp_path / "recording-ev-c.sqlite")
    assert db.execute("SELECT COUNT(*) FROM episode_results").fetchone()[0] == 4
    db.close()
    (aggregate,) = export_db(tmp_path / "recording-ev-c.sqlite", tmp_path)
    assert aggregate["num_episodes_total"] == 4 and "partial" not in aggregate


@pytest.mark.anyio
async def test_orchestrator_rejects_entries_sharing_a_name(tmp_path):
    """Two unnamed entries of one class would share recording rows and the shard work queue."""
    entry = {"benchmark": "tests.conftest:StubBenchmark", "episodes_per_task": 1}
    config = {"server": {"url": "ws://unused"}, "output_dir": str(tmp_path), "benchmarks": [entry, dict(entry)]}
    with pytest.raises(ValueError, match="StubBenchmark"):
        await Orchestrator(config, no_save=True).run()
    config["benchmarks"] = [{**entry, "name": "suite/a"}, {**entry, "name": "suite_a"}]  # same storage key
    with pytest.raises(ValueError, match="suite_a"):
        await Orchestrator(config, no_save=True).run()


@pytest.mark.anyio
async def test_serial_resume_rejects_changed_work_list_before_claiming_and_keeps_results(echo_server, tmp_path):
    """A reduced work list fails at resume with an actionable error before lookup; an unchanged resume completes it."""
    from vla_eval.recording import RecordingStore
    from vla_eval.results.export import export_db

    config = _config(echo_server, tmp_path, "compat", episodes=1)  # two tasks -> work items [0, 1]
    finish = RecordingStore.finish
    crashed = False

    def crash_once(self, eval_id, item):
        nonlocal crashed
        if not crashed:
            crashed = True
            raise KeyboardInterrupt
        return finish(self, eval_id, item)

    TaskRecordingStub.seen = []
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        with patch.object(RecordingStore, "finish", crash_once), pytest.raises(KeyboardInterrupt):
            await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-compat", no_save=False).run()
    assert [task["name"] for task in TaskRecordingStub.seen] == ["task_0"]

    db_path = tmp_path / "recording-ev-compat.sqlite"

    def snapshot() -> tuple[list[tuple], list[tuple]]:
        store = RecordingStore(db_path)
        try:
            queue = store._conn.execute(
                "SELECT item, task_idx, shard_id, done FROM work_queue WHERE eval_id = 'ev-compat-compat' ORDER BY item"
            ).fetchall()
            results = store._conn.execute(
                "SELECT sid, eid, task_name, episode_id, status FROM episode_results ORDER BY rowid"
            ).fetchall()
            return queue, results
        finally:
            store.close()

    queue_before, results_before = snapshot()
    assert queue_before == [(0, 0, 0, 0), (1, 1, None, 0)]
    assert [(row[2], row[3], row[4]) for row in results_before] == [("task_0", 0, "success")]

    changed = {
        "server": config["server"],
        "output_dir": config["output_dir"],
        "benchmarks": [{**config["benchmarks"][0], "params": {"num_tasks": 1}}],  # work items [0]
    }
    TaskRecordingStub.seen = []
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        with pytest.raises(ValueError) as excinfo:
            await Orchestrator(changed, shard_id=0, num_shards=1, eval_id="ev-compat", no_save=False).run()
    assert "restore the original work selection and ordering" in str(excinfo.value)
    assert "different evaluation ID" in str(excinfo.value)
    assert TaskRecordingStub.seen == []  # rejected before any claim/episode lookup
    assert snapshot() == (queue_before, results_before)
    (partial,) = export_db(db_path, tmp_path)
    assert partial.get("partial") is True and partial["num_episodes_total"] == 1

    # Compatible resume finishes the remaining item exactly once and preserves the recorded result.
    TaskRecordingStub.seen = []
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-compat", no_save=False).run()
    assert [task["name"] for task in TaskRecordingStub.seen] == ["task_1"]
    queue_after, results_after = snapshot()
    assert queue_after == [(0, 0, 0, 1), (1, 1, 0, 1)]
    assert [(row[2], row[3], row[4]) for row in results_after] == [
        ("task_0", 0, "success"),
        ("task_1", 0, "success"),
    ]
    (complete,) = export_db(db_path, tmp_path)
    assert "partial" not in complete
    assert complete["num_episodes_total"] == 2 and complete["mean_success"] == 1.0
    assert sorted((t["task"], ep["episode_id"]) for t in complete["tasks"] for ep in t["episodes"]) == [
        ("task_0", 0),
        ("task_1", 0),
    ]


@pytest.mark.anyio
async def test_serial_resume_rejects_reordered_persisted_queue_before_claiming(echo_server, tmp_path):
    from vla_eval.recording import RecordingStore

    db_path = tmp_path / "recording-ev-order.sqlite"
    store = RecordingStore(db_path)
    try:
        store.seed_queue("ev-order-order", [1, 0])
    finally:
        store.close()
    config = _config(echo_server, tmp_path, "order", episodes=1)  # current work items are [0, 1]
    TaskRecordingStub.seen = []
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        with pytest.raises(ValueError, match="restore the original work selection"):
            await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-order", no_save=False).run()
    assert TaskRecordingStub.seen == []
    store = RecordingStore(db_path)
    try:
        assert store._conn.execute(
            "SELECT item, task_idx, shard_id, done FROM work_queue WHERE eval_id = 'ev-order-order' ORDER BY item"
        ).fetchall() == [(0, 1, None, 0), (1, 0, None, 0)]
    finally:
        store.close()


@pytest.mark.anyio
async def test_changed_work_list_rejected_after_skipped_retry_and_resume_preserves_export(echo_server, tmp_path):
    from vla_eval.recording import RecordingStore
    from vla_eval.results.export import export_db

    SkipFirstResetStub.resets = []
    config = _config(echo_server, tmp_path, "sk", episodes=2)
    db_path = tmp_path / "recording-ev-sk.sqlite"
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=SkipFirstResetStub):
        await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-sk", no_save=False).run()
    assert len(SkipFirstResetStub.resets) == 5

    store = RecordingStore(db_path)
    try:
        queue_before = store._conn.execute(
            "SELECT item, task_idx, shard_id, done FROM work_queue WHERE eval_id = 'ev-sk-sk' ORDER BY item"
        ).fetchall()
        results_before = store._conn.execute(
            "SELECT sid, eid, task_name, episode_id, status FROM episode_results ORDER BY rowid"
        ).fetchall()
    finally:
        store.close()
    assert [row[4] for row in results_before].count("skipped") == 1

    changed = {
        "server": config["server"],
        "output_dir": config["output_dir"],
        "benchmarks": [{**config["benchmarks"][0], "episodes_per_task": 1}],
    }
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=SkipFirstResetStub):
        with pytest.raises(ValueError, match="restore the original work selection"):
            await Orchestrator(changed, shard_id=0, num_shards=1, eval_id="ev-sk", no_save=False).run()
    assert len(SkipFirstResetStub.resets) == 5
    store = RecordingStore(db_path)
    try:
        assert (
            store._conn.execute(
                "SELECT item, task_idx, shard_id, done FROM work_queue WHERE eval_id = 'ev-sk-sk' ORDER BY item"
            ).fetchall()
            == queue_before
        )
        assert (
            store._conn.execute(
                "SELECT sid, eid, task_name, episode_id, status FROM episode_results ORDER BY rowid"
            ).fetchall()
            == results_before
        )
    finally:
        store.close()

    with patch("vla_eval.orchestrator.resolve_import_string", return_value=SkipFirstResetStub):
        await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-sk", no_save=False).run()
    assert len(SkipFirstResetStub.resets) == 5
    (aggregate,) = export_db(db_path, tmp_path)
    assert "partial" not in aggregate
    assert aggregate["num_episodes_total"] == 4 and aggregate["mean_success"] == 1.0
    assert aggregate["error_counts"] == {}


# ---------------------------------------------------------------------------
# Phase 3: rejected resumes preserve prior state and clean up resources
# ---------------------------------------------------------------------------


def _phase3_db_snapshot(db_path: Path) -> dict[str, list[tuple]]:
    conn = sqlite3.connect(db_path)
    try:
        tables = ("run_metadata", "eval_metadata", "eval_shards", "episode_results", "work_queue", "step_rows")
        return {table: conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2, 3").fetchall() for table in tables}
    finally:
        conn.close()


@pytest.mark.anyio
async def test_rejected_resume_preserves_completed_shard_metadata_and_progress(echo_server, tmp_path):
    """An incompatible resume must not flip a completed shard row or create a progress file."""
    from vla_eval.results.export import export_db

    config = _config(echo_server, tmp_path, "meta", episodes=1)
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-meta", no_save=False).run()
    db_path = tmp_path / "recording-ev-meta.sqlite"
    before = _phase3_db_snapshot(db_path)
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT eval_id, shard_id, num_shards, complete FROM eval_shards").fetchall() == [
        ("ev-meta-meta", 0, 1, 1)
    ]
    conn.close()
    assert list(tmp_path.glob("*.progress")) == []
    (before_aggregate,) = export_db(db_path, tmp_path / "export_before")
    before_aggregate.pop("created_at", None)

    changed = {
        "server": config["server"],
        "output_dir": config["output_dir"],
        "benchmarks": [{**config["benchmarks"][0], "params": {"num_tasks": 1}}],
    }
    TaskRecordingStub.seen = []
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=TaskRecordingStub):
        with pytest.raises(ValueError, match="restore the original work selection"):
            await Orchestrator(changed, shard_id=0, num_shards=1, eval_id="ev-meta", no_save=False).run()
    assert TaskRecordingStub.seen == []
    assert _phase3_db_snapshot(db_path) == before
    assert list(tmp_path.glob("*.progress")) == []
    (after_aggregate,) = export_db(db_path, tmp_path / "export_after")
    after_aggregate.pop("created_at", None)
    assert after_aggregate == before_aggregate


@pytest.mark.anyio
async def test_rejected_resume_preserves_partial_progress_and_shard_state(echo_server, tmp_path):
    """Rejection must leave partial progress and incomplete shard state at their previously recorded values."""
    from vla_eval.recording import RecordingStore

    config = _config(echo_server, tmp_path, "part", episodes=2)
    finish = RecordingStore.finish
    crashed = False

    def crash_once(self, eval_id, item):
        nonlocal crashed
        if not crashed:
            crashed = True
            raise KeyboardInterrupt
        return finish(self, eval_id, item)

    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        with patch.object(RecordingStore, "finish", crash_once), pytest.raises(KeyboardInterrupt):
            await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-partial", no_save=False).run()
    progress = tmp_path / "part_shard0of1.progress"
    assert progress.exists()
    assert json.loads(progress.read_text()) == {"completed": 1, "total": 4, "errors": 0}
    db_path = tmp_path / "recording-ev-partial.sqlite"
    before = _phase3_db_snapshot(db_path)
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT eval_id, shard_id, num_shards, complete FROM eval_shards").fetchall() == [
        ("ev-partial-part", 0, 1, 0)
    ]
    conn.close()

    changed = {
        "server": config["server"],
        "output_dir": config["output_dir"],
        "benchmarks": [{**config["benchmarks"][0], "params": {"num_tasks": 1}}],
    }
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        with pytest.raises(ValueError, match="restore the original work selection"):
            await Orchestrator(changed, shard_id=0, num_shards=1, eval_id="ev-partial", no_save=False).run()
    assert _phase3_db_snapshot(db_path) == before
    assert json.loads(progress.read_text()) == {"completed": 1, "total": 4, "errors": 0}


@pytest.mark.anyio
async def test_fresh_sharded_run_still_marks_shard_incomplete_before_late_setup_error(echo_server, tmp_path):
    """Deferring the incomplete marker behind queue validation must not defer it past successful seeding."""
    config = {
        "server": {"url": echo_server},
        "output_dir": str(tmp_path),
        "benchmarks": [
            {
                "benchmark": "tests.conftest:StubBenchmark",
                "name": "badshard",
                "episodes_per_task": 1,
                "max_steps": 50,
                "params": {"done_at_step": 1, "num_tasks": 1},
                "recording": {
                    "output_dir": str(tmp_path / "episodes"),
                    "filename_stem": "{does_not_exist}_{status}",
                    "record_video": False,
                },
            }
        ],
    }
    with patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark):
        with pytest.raises(ValueError, match="filename_stem"):
            await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-mark", no_save=False).run()
    conn = sqlite3.connect(tmp_path / "recording-ev-mark.sqlite")
    try:
        assert conn.execute("SELECT eval_id, shard_id, num_shards, complete FROM eval_shards").fetchall() == [
            ("ev-mark-badshard", 0, 1, 0)
        ]
        assert conn.execute("SELECT item, task_idx, shard_id, done FROM work_queue").fetchall() == [(0, 0, None, 0)]
    finally:
        conn.close()


@pytest.mark.anyio
async def test_sharded_initialization_rolls_back_seed_if_incomplete_marker_fails(echo_server, tmp_path):
    """Queue seeding and the incomplete-shard marker are committed atomically."""
    from vla_eval.recording import RecordingStore

    config = _config(echo_server, tmp_path, "rollback", episodes=1)

    def fail_marker(self, *args, **kwargs):
        raise RuntimeError("marker boom")

    with (
        patch("vla_eval.orchestrator.resolve_import_string", return_value=StubBenchmark),
        patch.object(RecordingStore, "set_shard_complete", fail_marker),
    ):
        with pytest.raises(RuntimeError, match="marker boom"):
            await Orchestrator(config, shard_id=0, num_shards=1, eval_id="ev-rollback", no_save=False).run()
    conn = sqlite3.connect(tmp_path / "recording-ev-rollback.sqlite")
    try:
        assert conn.execute("SELECT COUNT(*) FROM work_queue").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM eval_shards").fetchone()[0] == 0
    finally:
        conn.close()
