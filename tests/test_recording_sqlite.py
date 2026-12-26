"""Recording transactions, multi-writer field merging, and result export."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from vla_eval.recording import (
    DEFAULT_FILENAME_STEM,
    EpisodeRecorder,
    NullEpisodeRecorder,
    RecordingError,
    RecordingStore,
    StepRecorder,
    db_path_for_eval,
    recording_filename_context,
)
from vla_eval.results.export import export_db, export_eval


# ---------------------------------------------------------------------------
# Schema / store
# ---------------------------------------------------------------------------


def test_store_accepts_pre_338_sqlite_with_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 31, 1))
    store = RecordingStore(tmp_path / "recording.sqlite")
    try:
        store.upsert_step_rows("s", "e", {0: {"reward": 1}})
        store.upsert_step_rows("s", "e", {0: {"success": True}})
        fields = store._conn.execute("SELECT fields FROM step_rows").fetchone()[0]
        assert json.loads(fields) == {"reward": 1, "success": True}
    finally:
        store.close()


def test_store_rejects_sqlite_without_upsert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 23, 0))
    with pytest.raises(RuntimeError, match="SQLite >= 3.24"):
        RecordingStore(tmp_path / "recording.sqlite")


def test_store_rejects_missing_json_and_closes_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = Mock()
    conn.execute.side_effect = sqlite3.OperationalError("no such function: json_patch")
    monkeypatch.setattr(sqlite3, "connect", Mock(return_value=conn))
    with pytest.raises(RuntimeError, match="SQLite JSON support"):
        RecordingStore(tmp_path / "recording.sqlite")
    conn.close.assert_called_once_with()


def test_default_filename_stem_renders_from_filename_context() -> None:
    """The default stem renders from orchestrator keys alone, with long benchmark names truncated."""
    ctx = recording_filename_context(benchmark_safe_name="b" * 200, task_idx=7, episode_id=2)

    rendered = (DEFAULT_FILENAME_STEM + ".jsonl").format(status="success", **ctx)

    assert rendered == "b" * 96 + "/task0007_ep0002_success.jsonl"


def test_store_schema_idempotent_across_processes(tmp_path: Path) -> None:
    """Two writers open the same DB; the second's CREATE TABLE IF NOT EXISTS is a no-op."""
    db = tmp_path / "recording.sqlite"
    s1 = RecordingStore(db)
    s2 = RecordingStore(db)
    try:
        s1.upsert_eval_metadata("ev1", "demo", {"benchmark": "demo"})
        s2.upsert_eval_metadata("ev1", "demo", {"benchmark": "demo-different"})  # ignored: first wins
    finally:
        s1.close()
        s2.close()

    conn = sqlite3.connect(str(db))
    rows = list(conn.execute("SELECT eval_id, safe_name, metadata FROM eval_metadata"))
    conn.close()
    assert len(rows) == 1
    assert json.loads(rows[0][2])["benchmark"] == "demo"


def test_store_step_upsert_field_union(tmp_path: Path) -> None:
    """``json_patch`` UPSERT must field-union, not overwrite the entire row."""
    db = tmp_path / "recording.sqlite"
    s = RecordingStore(db)
    try:
        s.upsert_step_rows(
            "s",
            "e",
            {
                0: {"reward": 0.5, "task": "pick"},
                1: {"reward": 0.6},
            },
        )
        # Second writer adds different fields for step 0; merges.
        s.upsert_step_rows(
            "s",
            "e",
            {
                0: {"inference_ms": 12.3, "task": "pick_overridden"},
                2: {"reward": 0.9},
            },
        )
    finally:
        s.close()

    conn = sqlite3.connect(str(db))
    rows = dict(conn.execute("SELECT step_id, fields FROM step_rows WHERE sid='s' AND eid='e'"))
    conn.close()

    step0 = json.loads(rows[0])
    # Disjoint fields preserved, overlapping field overwritten (last-writer wins per-key).
    assert step0 == {"reward": 0.5, "task": "pick_overridden", "inference_ms": 12.3}
    assert json.loads(rows[1]) == {"reward": 0.6}
    assert json.loads(rows[2]) == {"reward": 0.9}


def test_step_rows_handle_numpy(tmp_path: Path) -> None:
    """numpy arrays/scalars must round-trip as JSON arrays/numbers, not as strings.

    Regression: an earlier draft used ``json.dumps(..., default=str)`` which
    encoded ``np.array([1.5, 2.5])`` as the unparseable string ``"[1.5 2.5]"``.
    """
    db = tmp_path / "recording.sqlite"
    s = RecordingStore(db)
    try:
        s.upsert_step_rows(
            "s",
            "e",
            {
                0: {
                    "robot_state": np.array([0.1, 0.2, 0.3], dtype=np.float32),
                    "reward": np.float32(0.75),
                    "step_count": np.int64(7),
                },
            },
        )
    finally:
        s.close()

    conn = sqlite3.connect(str(db))
    fields = json.loads(conn.execute("SELECT fields FROM step_rows WHERE sid='s' AND eid='e'").fetchone()[0])
    conn.close()
    assert fields["robot_state"] == pytest.approx([0.1, 0.2, 0.3])
    assert fields["reward"] == pytest.approx(0.75)
    assert fields["step_count"] == 7


def test_jsonl_path_is_relative_to_db_dir(tmp_path: Path) -> None:
    """Regression: ``jsonl_path`` must be stored relative to the DB dir so that
    ``vla-eval export`` resolves it correctly when the run happened in Docker
    (output_dir=/workspace/results) but the merge happens on the host
    (output_dir=/mnt/host/...).
    """
    db_dir = tmp_path / "run"
    episodes_dir = db_dir / "episodes"
    db_dir.mkdir()
    episodes_dir.mkdir()
    store = RecordingStore(db_dir / "recording.sqlite")
    rec = EpisodeRecorder(
        store=store,
        sid="s",
        eid="e",
        eval_id="ev",
        output_dir=episodes_dir,
        filename_stem="task_{status}",
        context={},
        record_video=False,
    )
    rec.close(status="success", metrics={"success": True}, task_name="t", episode_id=0, steps=0)
    store.close()

    conn = sqlite3.connect(str(db_dir / "recording.sqlite"))
    (jsonl_path,) = conn.execute("SELECT jsonl_path FROM episode_results").fetchone()
    conn.close()
    assert jsonl_path == "episodes/task_success.jsonl"


# ---------------------------------------------------------------------------
# Multi-writer: orchestrator + model server -style fan-in
# ---------------------------------------------------------------------------


def test_multi_writer_field_union(tmp_path: Path) -> None:
    """Two *separate* RecordingStore instances on the same DB independently write
    step rows for the same (sid, eid, step_id) — they must field-union.

    Simulates the real production topology: the orchestrator's EpisodeRecorder
    in one Python process and the model server's StepRecorder in another.
    """
    db = tmp_path / "recording.sqlite"

    # Pretend writer A is the orchestrator (benchmark side).
    a = RecordingStore(db)
    a.upsert_step_rows(
        "s",
        "e",
        {
            0: {"reward": 0.1, "robot_state": [0.1, 0.2, 0.3]},
            1: {"reward": 0.2, "robot_state": [0.4, 0.5, 0.6]},
            2: {"reward": 0.3, "robot_state": [0.7, 0.8, 0.9]},
        },
    )

    # Pretend writer B is the model server (inference-trace side).
    b = RecordingStore(db)
    b.upsert_step_rows(
        "s",
        "e",
        {
            0: {"inference_ms": 11.1, "action_logits": [0.0, 1.0]},
            1: {"inference_ms": 12.2, "action_logits": [0.5, 0.5]},
            2: {"inference_ms": 13.3, "action_logits": [1.0, 0.0]},
        },
    )

    a.close()
    b.close()

    conn = sqlite3.connect(str(db))
    rows = {
        step_id: json.loads(fields)
        for step_id, fields in conn.execute(
            "SELECT step_id, fields FROM step_rows WHERE sid='s' AND eid='e' ORDER BY step_id"
        )
    }
    conn.close()

    assert rows[0] == {
        "reward": 0.1,
        "robot_state": [0.1, 0.2, 0.3],
        "inference_ms": 11.1,
        "action_logits": [0.0, 1.0],
    }
    assert rows[1]["reward"] == pytest.approx(0.2)
    assert rows[1]["inference_ms"] == pytest.approx(12.2)
    assert rows[2]["action_logits"] == [1.0, 0.0]


def test_step_recorder_external_caller(tmp_path: Path) -> None:
    """StepRecorder is the convenience API model-server code (e.g. a training pipeline) uses.

    It opens its own RecordingStore against the DB path the harness forwards in
    EPISODE_START, buffers rows in memory, and flushes them in a single
    transaction on ``close()``.
    """
    db = tmp_path / "recording.sqlite"
    # Harness side: open the DB and put an eval row (so the schema exists).
    primary = RecordingStore(db)
    primary.upsert_eval_metadata("ev", "demo", {"benchmark": "demo", "metric_keys": {"success": "mean"}})
    primary.upsert_step_rows("s", "e", {0: {"reward": 0.5}, 1: {"reward": 0.7}})
    primary.close()

    # Model-server side opens a StepRecorder on the same path.
    with StepRecorder(db, sid="s", eid="e") as rec:
        rec.record({"step": 0, "inference_ms": 9.9})
        rec.record({"step": 1, "inference_ms": 10.5})

    conn = sqlite3.connect(str(db))
    rows = {
        step_id: json.loads(fields)
        for step_id, fields in conn.execute("SELECT step_id, fields FROM step_rows WHERE sid='s' AND eid='e'")
    }
    conn.close()
    assert rows[0] == {"reward": 0.5, "inference_ms": 9.9}
    assert rows[1] == {"reward": 0.7, "inference_ms": 10.5}


# ---------------------------------------------------------------------------
# EpisodeRecorder
# ---------------------------------------------------------------------------


def _frame() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_null_recorder_is_strict_noop(tmp_path: Path) -> None:
    rec = NullEpisodeRecorder()
    rec.record_video(_frame())
    rec.record_step(reward=1.0)
    rec.close(status="success", metrics={"success": True})
    rec.close(status="success", metrics={})  # idempotent
    assert rec.is_active is False
    assert rec.sid == ""
    assert rec.eid == ""
    assert rec.db_path == ""


def test_episode_recorder_close_writes_steps_and_result(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "recording.sqlite")
    store.upsert_eval_metadata("ev", "demo", {"benchmark": "demo"})
    rec = EpisodeRecorder(
        store=store,
        sid="s",
        eid="e",
        eval_id="ev",
        output_dir=tmp_path,
        filename_stem="{env_id}_ep{episode_idx:04d}_{status}",
        context={"env_id": "demo", "episode_idx": 3},
        record_video=False,
    )
    rec.record_step(reward=0.1)
    rec.record_step(reward=0.2)
    rec.record_step(reward=0.3)
    rec.close(
        status="success",
        metrics={"success": True},
        task_name="demo_task",
        episode_id=3,
        steps=3,
        elapsed_sec=0.42,
    )
    store.close()

    conn = sqlite3.connect(str(tmp_path / "recording.sqlite"))
    er = conn.execute("SELECT task_name, status, jsonl_path FROM episode_results").fetchone()
    # jsonl_path is stored relative to the SQLite directory so vla-eval export
    # works regardless of host-vs-container path differences.
    assert er == ("demo_task", "success", "demo_ep0003_success.jsonl")
    step_rows = [json.loads(f) for (_, f) in conn.execute("SELECT step_id, fields FROM step_rows ORDER BY step_id")]
    assert [r["reward"] for r in step_rows] == [pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.3)]
    conn.close()


def test_episode_recorder_close_idempotent(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "recording.sqlite")
    rec = EpisodeRecorder(
        store=store,
        sid="s",
        eid="e",
        eval_id="ev",
        output_dir=tmp_path,
        filename_stem="ep_{status}",
        context={},
        record_video=False,
    )
    rec.close(status="success", metrics={})
    rec.close(status="success", metrics={})  # second call no-op
    store.close()
    conn = sqlite3.connect(str(tmp_path / "recording.sqlite"))
    count = conn.execute("SELECT COUNT(*) FROM episode_results").fetchone()[0]
    conn.close()
    assert count == 1


# ---------------------------------------------------------------------------
# vla-eval export
# ---------------------------------------------------------------------------


def _write_sample_db(tmp_path: Path) -> tuple[Path, str]:
    """Populate a recording DB with 1 eval + 2 successful + 1 failed episode."""
    db = db_path_for_eval(tmp_path, "ev")
    store = RecordingStore(db)
    store.upsert_eval_metadata(
        "ev",
        "demo_bench",
        {
            "benchmark": "demo_bench",
            "mode": "sync",
            "config": {"params": {"seed": 7}},
            "metric_keys": {"success": "mean"},
            "harness_version": "test",
            "server_info": {"model_server": "EchoServer"},
        },
    )
    # Three episodes.
    for i, status in enumerate(["success", "success", "fail"]):
        sid = "shard-0"
        eid = f"ep-{i}"
        store.upsert_step_rows(sid, eid, {0: {"reward": float(i)}, 1: {"reward": float(i) + 0.1}})
        store.upsert_episode_result(
            sid=sid,
            eid=eid,
            eval_id="ev",
            task_name="taskA",
            episode_id=i,
            status=status,
            metrics={"success": status == "success"},
            steps=2,
            elapsed_sec=0.1,
            context={"env_id": "demo", "episode_idx": i, "task_idx": 0},
            jsonl_path=str(tmp_path / f"demo_ep{i:04d}_{status}.jsonl"),
            failure_reason=None,
            failure_detail=None,
        )
    store.close()
    return db, "ev"


def test_export_db_emits_per_episode_jsonl_and_aggregate(tmp_path: Path) -> None:
    db, eval_id = _write_sample_db(tmp_path)
    aggregates = export_db(db, tmp_path)

    # Per-episode jsonls
    for i, status in enumerate(["success", "success", "fail"]):
        path = tmp_path / f"demo_ep{i:04d}_{status}.jsonl"
        assert path.exists(), f"missing {path}"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 1]
        assert rows[0]["reward"] == pytest.approx(float(i))

    # Aggregate
    assert len(aggregates) == 1
    body = aggregates[0]
    assert body["benchmark"] == "demo_bench"
    assert body["mode"] == "sync"
    assert body["seed"] == 7
    assert body["harness_version"] == "test"
    assert isinstance(body["num_errors"], int)
    assert body["server_info"] == {"model_server": "EchoServer"}
    assert body["metric_keys"] == {"success": "mean"}
    assert body["mean_success"] == pytest.approx(2 / 3, abs=1e-4)
    assert [t["task"] for t in body["tasks"]] == ["taskA"]
    assert body["tasks"][0]["mean_success"] == pytest.approx(2 / 3, abs=1e-4)
    assert body["tasks"][0]["num_episodes"] == 3
    # Aggregate JSON also written
    agg_path = tmp_path / "demo_bench_aggregate.json"
    assert agg_path.exists()
    on_disk = json.loads(agg_path.read_text())
    assert on_disk["benchmark"] == "demo_bench"


def test_export_prefers_recorded_results_over_task_fields(tmp_path: Path) -> None:
    db = db_path_for_eval(tmp_path, "ev")
    store = RecordingStore(db)
    store.upsert_eval_metadata("ev", "demo", {"metric_keys": {"success": "mean"}})
    recorder = EpisodeRecorder(
        store=store,
        sid="shard",
        eid="attempt",
        eval_id="ev",
        output_dir=tmp_path,
        filename_stem="demo",
        context={
            "scene": "kitchen",
            "episode_id": 99,
            "metrics": "success",
            "steps": 500,
            "failure_reason": "dropped object",
        },
    )
    recorder.close(status="success", task_name="pick", episode_id=2, metrics={"success": True}, steps=7)
    store.close()

    (aggregate,) = export_db(db, tmp_path)
    (task,) = aggregate["tasks"]
    (episode,) = task["episodes"]
    assert episode["scene"] == "kitchen"
    assert episode["episode_id"] == 2
    assert episode["metrics"] == {"success": True}
    assert task["avg_steps"] == 7
    assert aggregate["mean_success"] == 1.0
    assert aggregate["num_errors"] == 0


@pytest.mark.parametrize("identified", [False, True])
def test_export_selects_last_committed_attempt(tmp_path, identified):
    db, eval_id = _write_sample_db(tmp_path)
    store = RecordingStore(db)
    try:
        if not identified:
            store._conn.execute("UPDATE episode_results SET context = json_remove(context, '$.task_idx')")
        recorder = EpisodeRecorder(
            store=store,
            sid="retry",
            eid="retry",
            eval_id=eval_id,
            output_dir=tmp_path,
            filename_stem="retry",
            context={"task_idx": 0} if identified else {},
        )
        recorder.record_step(reward=99)
        recorder.close(status="success", metrics={"success": True}, task_name="taskA", episode_id=2)
        aggregate = export_db(db, tmp_path)[0]
        assert aggregate["num_episodes_total"] == (3 if identified else 4)
        assert aggregate["mean_success"] == (1 if identified else 0.75)
        assert json.loads((tmp_path / "retry.jsonl").read_text())["reward"] == 99
        assert store._conn.execute("SELECT COUNT(*) FROM episode_results").fetchone()[0] == 4
        # Same display name and episode number, but a distinct work item (e.g. another RoboTwin seed).
        other = EpisodeRecorder(
            store=store,
            sid="other",
            eid="other",
            eval_id=eval_id,
            output_dir=tmp_path,
            filename_stem="other",
            context={"task_idx": 1},
        )
        other.close(status="fail", metrics={"success": False}, task_name="taskA", episode_id=2)
        aggregate = export_db(db, tmp_path)[0]
        assert aggregate["num_episodes_total"] == (4 if identified else 5)
        assert aggregate["mean_success"] == (0.75 if identified else 0.6)
    finally:
        store.close()


def test_export_tracks_missing_interrupted_and_retried_shards(tmp_path):
    db, eval_id = _write_sample_db(tmp_path)
    store = RecordingStore(db)
    try:
        store.set_shard_complete(eval_id, 0, 2, complete=True)
        assert export_db(db, tmp_path)[0]["partial"] is True
        store.set_shard_complete(eval_id, 1, 2, complete=False)
        assert export_db(db, tmp_path)[0]["partial"] is True
        store.set_shard_complete(eval_id, 1, 2, complete=True)
        assert "partial" not in export_db(db, tmp_path)[0]
        store.set_shard_complete(eval_id, 0, 2, complete=False)
        assert export_db(db, tmp_path)[0]["partial"] is True
    finally:
        store.close()


def test_export_eval_wrapper(tmp_path: Path) -> None:
    db, eval_id = _write_sample_db(tmp_path)
    aggregates = export_eval(tmp_path, eval_id)
    assert len(aggregates) == 1
    assert aggregates[0]["eval_id"] == "ev"


def test_export_handles_missing_jsonl_path(tmp_path: Path) -> None:
    """Episode without a step buffer still produces an aggregate row, no jsonl."""
    db = db_path_for_eval(tmp_path, "ev")
    store = RecordingStore(db)
    store.upsert_eval_metadata("ev", "demo", {"benchmark": "demo", "metric_keys": {"success": "mean"}})
    # No step rows at all (e.g. benchmark.reset raised before first step).
    store.upsert_episode_result(
        sid="s",
        eid="e",
        eval_id="ev",
        task_name="t",
        episode_id=0,
        status="error",
        metrics={"success": False},
        steps=0,
        elapsed_sec=0.0,
        context={"env_id": "x", "episode_idx": 0},
        jsonl_path=str(tmp_path / "x_ep0000_error.jsonl"),
        failure_reason="server_unreachable",
        failure_detail="boom",
    )
    store.close()

    aggregates = export_db(db, tmp_path)
    assert aggregates[0]["mean_success"] == 0.0
    # No step rows → no per-episode jsonl was written.
    assert not (tmp_path / "x_ep0000_error.jsonl").exists()
    # But the aggregate captures the failure.
    body = aggregates[0]
    failed = body["tasks"][0]["episodes"][0]
    assert failed["failure_reason"] == "server_unreachable"


# --------------------------------------------------------------------------
# Host translation (VLA_EVAL_HOST_OUTPUT_DIR) for cross-container db_path
# --------------------------------------------------------------------------


def test_host_translate_no_env(monkeypatch, tmp_path):
    """Env unset → passthrough."""
    monkeypatch.delenv("VLA_EVAL_HOST_OUTPUT_DIR", raising=False)
    from vla_eval.recording import _host_translate

    p = tmp_path / "recording-x.sqlite"
    assert _host_translate(p) == p


def test_host_translate_rewrites_container_prefix(monkeypatch, tmp_path):
    """Env set + container-prefix path → host root rewrite."""
    monkeypatch.setenv("VLA_EVAL_HOST_OUTPUT_DIR", str(tmp_path))
    from vla_eval.recording import _host_translate

    container_path = Path("/workspace/results/recording-abc.sqlite")
    out = _host_translate(container_path)
    assert out == tmp_path / "recording-abc.sqlite"


def test_host_translate_leaves_unrelated_path_alone(monkeypatch, tmp_path):
    """Env set + path outside container prefix → passthrough."""
    monkeypatch.setenv("VLA_EVAL_HOST_OUTPUT_DIR", str(tmp_path))
    from vla_eval.recording import _host_translate

    p = Path("/some/other/place/recording-y.sqlite")
    assert _host_translate(p) == p


def test_recording_store_rollback_journal(tmp_path):
    db = tmp_path / "rec.sqlite"
    store = RecordingStore(db)
    try:
        assert store._conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert store._conn.execute("PRAGMA synchronous").fetchone()[0] == 3
        assert db.stat().st_mode & 0o777 == 0o666
        store.upsert_step_rows("s", "e", {0: {"x": 1}})
        assert not Path(str(db) + "-wal").exists()
        assert not Path(str(db) + "-shm").exists()
    finally:
        store.close()


def test_failed_step_batch_rolls_back(tmp_path):
    store = RecordingStore(tmp_path / "rec.sqlite")
    try:
        store._conn.execute(
            "CREATE TRIGGER reject_step BEFORE INSERT ON step_rows "
            "WHEN NEW.step_id = 1 BEGIN SELECT RAISE(ABORT, 'rejected'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="rejected"):
            store.upsert_step_rows("s", "e", {0: {"x": 1}, 1: {"x": 2}})
        assert store._conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0] == 0
        store.upsert_step_rows("s", "e", {2: {"x": 3}})
    finally:
        store.close()


def test_run_metadata_keeps_identity_and_original_config(tmp_path):
    store = RecordingStore(tmp_path / "rec.sqlite")
    try:
        store.set_run_metadata("original", {"tracking": {"report_to": "none"}})
        store.set_run_metadata("original", {"tracking": {"report_to": "wandb"}})
        with pytest.raises(ValueError, match="belongs to evaluation original"):
            store.set_run_metadata("different", {})
        row = store._conn.execute("SELECT eval_id, config FROM run_metadata").fetchone()
        assert row == ("original", json.dumps({"tracking": {"report_to": "none"}}))
    finally:
        store.close()


def test_run_metadata_excludes_resolved_credentials(tmp_path):
    db = tmp_path / "rec.sqlite"
    store = RecordingStore(db)
    try:
        store.set_run_metadata(
            "original",
            {
                "docker": {"env": ["API_KEY=secret-docker-value"]},
                "server": {"url": "ws://user:secret-server-value@example"},
                "tracking": {"report_to": "wandb", "api_key": "secret-tracker-value"},
                "custom_token": "secret-custom-value",
            },
        )
        config = json.loads(store._conn.execute("SELECT config FROM run_metadata").fetchone()[0])
        assert config == {"tracking": {"report_to": "wandb"}}
    finally:
        store.close()
    assert b"secret-" not in db.read_bytes()


def test_episode_result_failure_rolls_back_steps(tmp_path, monkeypatch):
    store = RecordingStore(tmp_path / "rec.sqlite")
    recorder = EpisodeRecorder(
        store=store,
        sid="s",
        eid="e",
        eval_id="ev",
        output_dir=tmp_path,
        filename_stem="ep_{status}",
        context={},
    )
    recorder.record_step(reward=1)

    def fail(**kwargs):
        raise RuntimeError("result failed")

    monkeypatch.setattr(store, "upsert_episode_result", fail)
    try:
        with pytest.raises(RecordingError, match="Failed to save episode"):
            recorder.close(status="success", metrics={})
        assert store._conn.execute("SELECT COUNT(*) FROM step_rows").fetchone()[0] == 0
    finally:
        store.close()


def _concurrent_writer(db, index, start):
    store = RecordingStore(db)
    try:
        start.wait(20)
        for episode in range(8):
            store.upsert_step_rows("shared", str(episode), {step: {str(index): step} for step in range(10)})
    finally:
        store.close()


def test_concurrent_processes_preserve_fields(tmp_path):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    db = tmp_path / "rec.sqlite"
    processes = [ctx.Process(target=_concurrent_writer, args=(db, i, start)) for i in range(4)]
    try:
        for process in processes:
            process.start()
        start.set()
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
        with sqlite3.connect(db) as conn:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            rows = conn.execute("SELECT step_id, fields FROM step_rows").fetchall()
            assert len(rows) == 80
            for step, fields in rows:
                assert json.loads(fields) == {str(i): step for i in range(4)}
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()


def _crash_writer(db):
    import os

    store = RecordingStore(db)
    store.upsert_step_rows("s", "committed", {0: {"x": 1}})
    with store.transaction():
        store.upsert_step_rows("s", "uncommitted", {0: {"x": 2}})
        os._exit(7)


def test_process_crash_preserves_only_committed_rows(tmp_path):
    import multiprocessing

    db = tmp_path / "rec.sqlite"
    process = multiprocessing.get_context("spawn").Process(target=_crash_writer, args=(db,))
    process.start()
    try:
        process.join(30)
        assert process.exitcode == 7
        store = RecordingStore(db)
        try:
            assert store._conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert store._conn.execute("SELECT eid FROM step_rows").fetchall() == [("committed",)]
        finally:
            store.close()
    finally:
        if process.is_alive():
            process.terminate()
        process.join()


def test_export_releases_db_before_artifact_writes(tmp_path, monkeypatch):
    from vla_eval.results import export

    db, _ = _write_sample_db(tmp_path)
    original = export._write_jsonl_atomic
    calls = []

    def write(path, rows):
        with sqlite3.connect(db, timeout=0) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE episode_results SET metrics = ?", (json.dumps({"success": False}),))
        calls.append(path)
        original(path, rows)

    monkeypatch.setattr(export, "_write_jsonl_atomic", write)
    aggregates = export.export_db(db, tmp_path)
    assert calls
    assert aggregates[0]["mean_success"] == pytest.approx(2 / 3, abs=1e-4)
    assert export.export_db(db, tmp_path)[0]["mean_success"] == 0


def test_idle_wal_database_can_be_reopened(tmp_path):
    db = tmp_path / "legacy.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE preserved (value INTEGER)")
        conn.execute("INSERT INTO preserved VALUES (42)")
    conn.close()
    store = RecordingStore(db)
    try:
        assert store._conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert store._conn.execute("SELECT value FROM preserved").fetchone()[0] == 42
    finally:
        store.close()


def test_readonly_directory_reports_journal_permission_requirement(tmp_path):
    import os

    if os.geteuid() == 0:
        pytest.skip()
    directory = tmp_path / "recording"
    directory.mkdir()
    db = directory / "rec.sqlite"
    RecordingStore(db).close()
    directory.chmod(0o555)
    try:
        with pytest.raises(PermissionError, match="rollback journals"):
            RecordingStore(db)
    finally:
        directory.chmod(0o755)


def test_work_queue_claims(tmp_path: Path) -> None:
    """Two shards share a queue: each works its own block forward, no item runs twice, the loaded task comes first,
    an idle shard steals from the end of another block, and a rerun resumes its own unfinished item."""
    db = tmp_path / "q.sqlite"
    a, b = RecordingStore(db), RecordingStore(db)
    for store in (a, b):
        store.seed_queue("ev", [0, 0, 0, 1, 1, 1])  # idempotent; blocks 0-2 and 3-5
    assert a.claim("ev", 0, None, 2) == 0
    assert b.claim("ev", 1, None, 2) == 3
    assert a.claim("ev", 0, 0, 2) == 0  # item 0 unfinished: a rerun of shard 0 gets it back
    for item in (0, 3):
        a.finish("ev", item)
    for item in (1, 2):
        assert a.claim("ev", 0, 0, 2) == item
        a.finish("ev", item)
    assert a.claim("ev", 0, 0, 2) == 5  # own block done: steal from the end of shard 1's
    assert b.claim("ev", 1, 1, 2) == 4
    for item in (4, 5):
        a.finish("ev", item)
    assert a.claim("ev", 0, 1, 2) is None and b.claim("ev", 1, 1, 2) is None


def test_work_queue_idle_shards_help_the_most_behind(tmp_path: Path) -> None:
    """Idle shards take from the block with the most unclaimed items, so they spread instead of piling up."""
    store = RecordingStore(tmp_path / "q.sqlite")
    store.seed_queue("ev", [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3)  # 4 shards, blocks of 3, one task each
    for item in (9, 10):  # shard 3 is nearly done; shards 1 and 2 have not started
        store.claim("ev", 3, None, 4)
        store.finish("ev", item)
    for item in range(3):  # shard 0 finishes its own block
        assert store.claim("ev", 0, 0, 4) == item
        store.finish("ev", item)
    assert store.claim("ev", 0, 0, 4) == 8  # blocks 1 and 2 tie (3 left each): the later one, from its end
    assert store.claim("ev", 3, 3, 4) == 11  # shard 3 finishes its own block first
    store.finish("ev", 11)
    assert store.claim("ev", 3, 3, 4) == 5  # block 1 now has the most left (3 vs 2)


def test_work_queue_empty_block_steals(tmp_path: Path) -> None:
    """With fewer items than shards a shard's block can be empty; it then takes from the end of another."""
    store = RecordingStore(tmp_path / "q.sqlite")
    store.seed_queue("ev", [0, 1])
    assert store.claim("ev", 2, None, 3) == 1


def test_work_queue_release(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "q.sqlite")
    store.seed_queue("ev", [0, 0])
    assert store.claim("ev", 0, None, 2) == 0
    store.finish("ev", 0)
    store.release([("ev", 0)])
    assert store.queue_progress("ev") == (0, 2)
    assert store.claim("ev", 1, None, 2) == 1
    store.finish("ev", 1)
    assert store.claim("ev", 1, None, 2) == 0


def test_work_queue_exclusive_claims_keep_tasks_whole(tmp_path: Path) -> None:
    """``exclusive``: a shard never takes an item of a task another shard has claimed, even once it is done."""
    store = RecordingStore(tmp_path / "q.sqlite")
    store.seed_queue("ev", [0, 0, 0, 1])  # shard 0's block holds task 0's first two items, shard 1's the rest
    assert store.claim("ev", 0, None, 2, exclusive=True) == 0
    assert store.claim("ev", 1, None, 2, exclusive=True) == 3  # not item 2: task 0 is shard 0's
    store.finish("ev", 3)
    assert store.claim("ev", 1, 1, 2, exclusive=True) is None
    assert store.claim("ev", 1, 1, 2) == 2  # without exclusive it would help with task 0
    store.close()


def test_finish_claimed_leaves_unclaimed_items(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "q.sqlite")
    store.seed_queue("ev", [0, 0])
    assert store.claim("ev", 0, None, 1) == 0
    store.finish_claimed("ev", [0, 1])
    assert store.queue_progress("ev") == (1, 2)
    store.close()


# ---------------------------------------------------------------------------
# Work queue compatibility
# ---------------------------------------------------------------------------


def _queue_rows(store: RecordingStore, eval_id: str) -> list[tuple[int, int, int | None, int]]:
    return store._conn.execute(
        "SELECT item, task_idx, shard_id, done FROM work_queue WHERE eval_id = ? ORDER BY item", (eval_id,)
    ).fetchall()


def _snapshot_tables(store: RecordingStore) -> dict[str, list[tuple]]:
    tables = ("run_metadata", "eval_metadata", "eval_shards", "episode_results", "work_queue", "step_rows")
    return {table: store._conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall() for table in tables}


def _join_threads(threads: list[threading.Thread]) -> None:
    for thread in threads:
        thread.join(timeout=15)
        assert not thread.is_alive(), "worker thread did not finish"


def test_work_queue_fresh_and_identical_resume(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "q.sqlite")
    try:
        store.seed_queue("fresh", [0, 0, 1, 1])
        expected = [(0, 0, None, 0), (1, 0, None, 0), (2, 1, None, 0), (3, 1, None, 0)]
        assert _queue_rows(store, "fresh") == expected
        store.seed_queue("fresh", [0, 0, 1, 1])  # identical resume is idempotent and preserves repeats
        assert _queue_rows(store, "fresh") == expected

        store.seed_queue("empty", [])
        store.seed_queue("empty", [])
        assert _queue_rows(store, "empty") == []
        assert store.queue_progress("empty") == (0, 0)
        assert store.claim("empty", 0, None, 1) is None
    finally:
        store.close()


@pytest.mark.parametrize(
    ("original", "incoming"),
    [
        ([0, 1], [0]),
        ([0, 1], [0, 1, 2]),
        ([0, 1], [1, 0]),
        ([0, 0, 1], [0, 1, 1]),
        ([0, 0, 1, 1], [0, 0]),
        ([0, 1], []),
        ([0, 1], [2, 1]),
    ],
)
def test_work_queue_rejects_changed_work_list_and_preserves_state(
    tmp_path: Path, original: list[int], incoming: list[int]
) -> None:
    store = RecordingStore(tmp_path / "q.sqlite")
    try:
        store.set_run_metadata("ev", {"tracking": {"report_to": "none"}})
        store.upsert_eval_metadata("ev", "demo", {"benchmark": "demo", "config": {"x": 1}})
        store.set_shard_complete("ev", 0, 2, complete=False)
        store.seed_queue("ev", original)
        assert store.claim("ev", shard_id=0, task_idx=None, num_shards=2) == 0
        store.finish("ev", 0)
        assert store.claim("ev", shard_id=0, task_idx=None, num_shards=2) == 1
        store.upsert_episode_result(
            sid="s",
            eid="e",
            eval_id="ev",
            task_name="task_0",
            episode_id=0,
            status="success",
            metrics={"success": True},
            steps=1,
            elapsed_sec=0.1,
            context={"task_idx": 0, "episode_id": 0},
            jsonl_path="",
            failure_reason=None,
            failure_detail=None,
        )
        store.upsert_step_rows("s", "e", {0: {"reward": 1.0}})
        before = _snapshot_tables(store)

        with pytest.raises(ValueError) as excinfo:
            store.seed_queue("ev", incoming)

        message = str(excinfo.value)
        assert "ev" in message
        assert "restore the original work selection and ordering" in message
        assert "different evaluation ID" in message
        assert _snapshot_tables(store) == before
    finally:
        store.close()


def test_work_queue_validation_checks_item_positions(tmp_path: Path) -> None:
    """A legacy/malformed queue whose task order matches but item numbers do not is rejected."""
    store = RecordingStore(tmp_path / "q.sqlite")
    try:
        store._conn.executemany(
            "INSERT INTO work_queue (eval_id, item, task_idx) VALUES (?, ?, ?)",
            [("ev", 0, 0), ("ev", 2, 1)],
        )
        with pytest.raises(ValueError, match="at item 1"):
            store.seed_queue("ev", [0, 1])
        assert _queue_rows(store, "ev") == [(0, 0, None, 0), (2, 1, None, 0)]
    finally:
        store.close()


def test_work_queue_empty_initialization_is_indistinguishable_without_rows(tmp_path: Path) -> None:
    """Empty seeding creates no persisted marker, so a later non-empty seed initializes the queue."""
    store = RecordingStore(tmp_path / "q.sqlite")
    try:
        store.seed_queue("ev", [])
        store.seed_queue("ev", [])
        assert store.queue_progress("ev") == (0, 0)
        store.seed_queue("ev", [0, 1])
        assert _queue_rows(store, "ev") == [(0, 0, None, 0), (1, 1, None, 0)]
        with pytest.raises(ValueError, match="different evaluation ID"):
            store.seed_queue("ev", [])
    finally:
        store.close()


def test_work_queue_restart_preserves_compatibility_and_results(tmp_path: Path) -> None:
    db = tmp_path / "q.sqlite"
    first = RecordingStore(db)
    first.upsert_eval_metadata("ev", "demo", {"benchmark": "demo", "config": {"x": 1}})
    first.seed_queue("ev", [0, 1])
    assert first.claim("ev", shard_id=0, task_idx=None, num_shards=2) == 0
    first.finish("ev", 0)
    assert first.claim("ev", shard_id=1, task_idx=None, num_shards=2) == 1
    first.upsert_episode_result(
        sid="s",
        eid="e",
        eval_id="ev",
        task_name="task_0",
        episode_id=0,
        status="success",
        metrics={"success": True},
        steps=1,
        elapsed_sec=0.1,
        context={"task_idx": 0, "episode_id": 0},
        jsonl_path="",
        failure_reason=None,
        failure_detail=None,
    )
    before = _snapshot_tables(first)
    first.close()

    reopened = RecordingStore(db)
    try:
        reopened.seed_queue("ev", [0, 1])  # compatible resume on a fresh connection
        assert _snapshot_tables(reopened) == before
        with pytest.raises(ValueError, match="restore the original work selection"):
            reopened.seed_queue("ev", [1, 0])
        assert _snapshot_tables(reopened) == before
        assert reopened.claim("ev", shard_id=1, task_idx=None, num_shards=2) == 1
        reopened.finish("ev", 1)
        assert reopened.queue_progress("ev") == (2, 2)
        assert reopened.completed_results("ev") == [
            {"task_name": "task_0", "task_idx": 0, "episode_id": 0, "status": "success", "metrics": {"success": True}}
        ]
    finally:
        reopened.close()


def test_work_queue_eval_ids_are_independent(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "q.sqlite")
    try:
        store.seed_queue("a", [0, 1])
        store.seed_queue("b", [1, 1, 0])
        with pytest.raises(ValueError, match="'a'"):
            store.seed_queue("a", [1, 0])
        assert _queue_rows(store, "a") == [(0, 0, None, 0), (1, 1, None, 0)]
        assert _queue_rows(store, "b") == [(0, 1, None, 0), (1, 1, None, 0), (2, 0, None, 0)]
        store.seed_queue("b", [1, 1, 0])
        assert store.claim("a", 0, None, 1) == 0
        assert store.claim("b", 0, None, 1) == 0
    finally:
        store.close()


def test_work_queue_seed_rolls_back_with_caller_transaction(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path / "q.sqlite")
    try:
        with pytest.raises(RuntimeError, match="abort"):
            with store.transaction():
                store.seed_queue("ev", [0, 1])
                raise RuntimeError("abort")
        assert _queue_rows(store, "ev") == []
    finally:
        store.close()


def test_work_queue_validation_is_atomic_against_uncommitted_seed(tmp_path: Path) -> None:
    """Validation must see a concurrent writer's committed rows, not an empty pre-transaction snapshot."""
    db = tmp_path / "q.sqlite"
    writer = RecordingStore(db)
    ready = threading.Event()
    go = threading.Event()
    saw_select = threading.Event()
    outcomes: list[BaseException | None] = []

    def seed() -> None:
        contender = RecordingStore(db)

        def trace(statement: str) -> None:
            if "SELECT item, task_idx FROM work_queue" in statement:
                saw_select.set()

        try:
            contender._conn.set_trace_callback(trace)
            ready.set()
            go.wait(timeout=10)
            try:
                contender.seed_queue("ev", [1, 0])
            except BaseException as exc:
                outcomes.append(exc)
            else:
                outcomes.append(None)
        finally:
            contender._conn.set_trace_callback(None)
            contender.close()

    try:
        thread = threading.Thread(target=seed)
        thread.start()
        assert ready.wait(timeout=10)
        writer._conn.execute("BEGIN IMMEDIATE")
        writer._conn.executemany(
            "INSERT INTO work_queue (eval_id, item, task_idx) VALUES (?, ?, ?)",
            [("ev", 0, 0), ("ev", 1, 1)],
        )
        go.set()
        # Correct code blocks on BEGIN IMMEDIATE before its SELECT; a check outside the transaction
        # executes the SELECT against the uncommitted snapshot.
        saw_select.wait(0.3)
        writer._conn.commit()
        _join_threads([thread])

        assert len(outcomes) == 1 and isinstance(outcomes[0], ValueError)
        assert "restore the original work selection" in str(outcomes[0])
        assert _queue_rows(writer, "ev") == [(0, 0, None, 0), (1, 1, None, 0)]
    finally:
        writer.close()


def test_work_queue_concurrent_identical_initialization_and_claims(tmp_path: Path) -> None:
    db = tmp_path / "q.sqlite"
    seq = [0, 0, 1, 1, 2, 2, 3, 3]
    barrier = threading.Barrier(4)
    claims: list[int] = []
    errors: list[str] = []

    def worker(shard: int) -> None:
        store = RecordingStore(db)
        try:
            barrier.wait(timeout=10)
            store.seed_queue("ev", seq)
            while (item := store.claim("ev", shard, None, 4)) is not None:
                claims.append(item)
                store.finish("ev", item)
        except BaseException as exc:
            errors.append(repr(exc))
        finally:
            store.close()

    threads = [threading.Thread(target=worker, args=(shard,)) for shard in range(4)]
    for thread in threads:
        thread.start()
    _join_threads(threads)

    assert errors == []
    assert sorted(claims) == list(range(len(seq)))
    assert len(claims) == len(set(claims))
    verify = RecordingStore(db)
    try:
        assert verify.queue_progress("ev") == (len(seq), len(seq))
        assert all(done == 1 and shard is not None for _, _, shard, done in _queue_rows(verify, "ev"))
    finally:
        verify.close()


@pytest.mark.parametrize(("left", "right"), [([0, 1], [1, 0]), ([0, 1], [0])])
def test_work_queue_concurrent_incompatible_seed_allows_one_winner(
    tmp_path: Path, left: list[int], right: list[int]
) -> None:
    for attempt in range(20):
        db = tmp_path / f"q-{attempt}.sqlite"
        barrier = threading.Barrier(2)
        outcomes: list[tuple[str, list[int], str]] = []

        def worker(seq: list[int]) -> None:
            store = RecordingStore(db)
            try:
                barrier.wait(timeout=10)
                store.seed_queue("ev", seq)
            except ValueError as exc:
                outcomes.append(("rejected", seq, str(exc)))
            except BaseException as exc:
                outcomes.append(("error", seq, repr(exc)))
            else:
                outcomes.append(("accepted", seq, ""))
            finally:
                store.close()

        threads = [threading.Thread(target=worker, args=(seq,)) for seq in (left, right)]
        for thread in threads:
            thread.start()
        _join_threads(threads)

        errors = [outcome for outcome in outcomes if outcome[0] == "error"]
        accepted = [outcome for outcome in outcomes if outcome[0] == "accepted"]
        rejected = [outcome for outcome in outcomes if outcome[0] == "rejected"]
        assert errors == []
        assert len(accepted) == 1 and len(rejected) == 1
        assert "restore the original work selection" in rejected[0][2]
        winner = accepted[0][1]
        conn = sqlite3.connect(db)
        try:
            rows = conn.execute("SELECT item, task_idx FROM work_queue ORDER BY item").fetchall()
        finally:
            conn.close()
        assert rows == [(i, task) for i, task in enumerate(winner)]


def test_work_queue_concurrent_claims_and_resumes(tmp_path: Path) -> None:
    db = tmp_path / "q.sqlite"
    seq = [0, 0, 1, 1, 2, 2, 3, 3]
    init = RecordingStore(db)
    init.seed_queue("ev", seq)
    init.close()

    barrier = threading.Barrier(4)
    claims: list[int] = []
    errors: list[str] = []
    rejections: list[str] = []

    def claimer(shard: int) -> None:
        store = RecordingStore(db)
        try:
            barrier.wait(timeout=10)
            while (item := store.claim("ev", shard, None, 3)) is not None:
                claims.append(item)
                store.finish("ev", item)
        except BaseException as exc:
            errors.append(repr(exc))
        finally:
            store.close()

    def resumer() -> None:
        store = RecordingStore(db)
        try:
            barrier.wait(timeout=10)
            for _ in range(5):
                store.seed_queue("ev", seq)
                try:
                    store.seed_queue("ev", [0, 1])
                except ValueError as exc:
                    rejections.append(str(exc))
                else:
                    errors.append("incompatible resume was accepted")
        except BaseException as exc:
            errors.append(repr(exc))
        finally:
            store.close()

    threads = [threading.Thread(target=claimer, args=(shard,)) for shard in range(3)]
    threads.append(threading.Thread(target=resumer))
    for thread in threads:
        thread.start()
    _join_threads(threads)

    assert errors == []
    assert len(rejections) == 5
    assert sorted(claims) == list(range(len(seq)))
    assert len(claims) == len(set(claims))
    verify = RecordingStore(db)
    try:
        assert verify.queue_progress("ev") == (len(seq), len(seq))
    finally:
        verify.close()


def test_work_queue_concurrent_eval_ids_in_one_database(tmp_path: Path) -> None:
    db = tmp_path / "q.sqlite"
    barrier = threading.Barrier(2)
    jobs = [("a", [0, 0, 1]), ("b", [2, 1, 0])]
    outcomes: dict[str, list[int]] = {}
    errors: list[str] = []

    def worker(eval_id: str, seq: list[int]) -> None:
        store = RecordingStore(db)
        try:
            barrier.wait(timeout=10)
            store.seed_queue(eval_id, seq)
            claimed: list[int] = []
            while (item := store.claim(eval_id, 0, None, 1)) is not None:
                claimed.append(item)
                store.finish(eval_id, item)
            outcomes[eval_id] = claimed
        except BaseException as exc:
            errors.append(repr(exc))
        finally:
            store.close()

    threads = [threading.Thread(target=worker, args=job) for job in jobs]
    for thread in threads:
        thread.start()
    _join_threads(threads)

    assert errors == []
    assert outcomes == {"a": [0, 1, 2], "b": [0, 1, 2]}
    verify = RecordingStore(db)
    try:
        assert verify.queue_progress("a") == (3, 3)
        assert verify.queue_progress("b") == (3, 3)
        assert _queue_rows(verify, "a") == [(0, 0, 0, 1), (1, 0, 0, 1), (2, 1, 0, 1)]
        assert _queue_rows(verify, "b") == [(0, 2, 0, 1), (1, 1, 0, 1), (2, 0, 0, 1)]
    finally:
        verify.close()
