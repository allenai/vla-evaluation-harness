"""Pure layout accounting. No simulator, adapter or model imports."""

from websockets.exceptions import ProtocolError

from vla_eval.benchmarks.robodojo.rounds import failed_batch, is_infra_error, physx_rerun


def test_failed_batch_counts_only_assigned_stable_layouts():
    results, skips = failed_batch(
        [0, 1, 2, 3, 4],
        [40, 41, 42, 43, None],
        {0: 40, 1: 41, 2: 42},
        {1},
        ValueError("bad action"),
        retry_empty=False,
    )
    assert results == {
        i: {"success": False, "score": 0.0, "layout_id": 40 + i, "error": "ValueError: bad action"} for i in (0, 2)
    }
    assert {i: skip.metrics for i, skip in skips.items()} == {1: {"layout_ids": [41]}, 3: {"layout_ids": [43]}, 4: {}}
    assert skips[1].retry and skips[3].retry and not skips[4].retry


def test_physx_refills_only_broken_slots_and_spends_reset_unstable_siblings():
    queue = [50, 51, 52]
    rerun, spent = physx_rerun(4, {0: 40, 1: 41, 2: 42, 3: 43}, {2, 0}, {41}, queue)
    assert rerun is not None
    assert rerun == [50, None, 51, 43] and spent == [40, 41, 42] and queue == [52]
    # An exception on the rerun must leave the empty slot's quota available for layout 52.
    _, skips = failed_batch([0, 1, 2, 3], rerun, {0: 50, 2: 51, 3: 43}, set(), ValueError(), retry_empty=True)
    assert skips[1].retry


def test_physx_advances_when_no_layout_remains():
    assert physx_rerun(3, {0: 40, 1: 41}, {0}, {41}, []) == (None, [40, 41])


def test_physx_rerun_discards_layouts_reset_never_assigned():
    assert physx_rerun(3, {0: 40}, {0}, set(), [50]) == ([50, None, None], [40])


def test_infrastructure_errors_are_distinct_from_policy_failures():
    for error in (
        ImportError(),
        ConnectionError(),
        TimeoutError(),
        PermissionError(),
        FileNotFoundError(),
        ProtocolError(),
    ):
        assert is_infra_error(error)
    assert not is_infra_error(ValueError("invalid action"))
