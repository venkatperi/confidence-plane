"""
tests/test_collector.py
========================
Async correctness tests for ConfidencePlane.

These tests verify the async/sync duality described in paper §3.1:

  - submit_record() is non-blocking
  - await_record_processed() provides a happens-before guarantee
  - query_gate() flushes all pending records before evaluating
  - Multiple run_ids are tracked independently

All tests are async (pytest-asyncio, asyncio_mode="auto").
"""

from __future__ import annotations

import asyncio

import pytest

from confidence_plane.collector import ConfidencePlane
from confidence_plane.policies import GateAction, ThresholdGatePolicy
from confidence_plane.records import ConfidenceRecord
from tests.conftest import make_record, make_state


# ===========================================================================
# Lifecycle tests
# ===========================================================================

class TestLifecycle:

    async def test_start_and_stop(self):
        """Plane starts and stops cleanly without hanging."""
        plane = ConfidencePlane()
        await plane.start()
        assert plane._processing_task is not None
        await plane.stop()
        assert plane._processing_task is None

    async def test_start_is_idempotent(self):
        """Calling start() twice should not create a second task."""
        plane = ConfidencePlane()
        await plane.start()
        task_1 = plane._processing_task
        await plane.start()
        task_2 = plane._processing_task
        assert task_1 is task_2
        await plane.stop()

    async def test_stop_before_start_is_safe(self):
        """stop() on a never-started plane should be a no-op."""
        plane = ConfidencePlane()
        await plane.stop()  # should not raise

    async def test_query_gate_raises_if_not_started(self):
        """Querying a gate on an unstarted plane must raise RuntimeError."""
        plane = ConfidencePlane()
        with pytest.raises(RuntimeError, match="started"):
            await plane.query_gate("run1", "gate1")


# ===========================================================================
# Basic record submission and state update
# ===========================================================================

class TestRecordSubmission:

    async def test_single_record_appears_in_state(self, plane: ConfidencePlane):
        """
        After submit + await_record_processed, the record is in RunConfidenceState.

        This verifies the happens-before guarantee of await_record_processed():
        the caller can rely on the state being up-to-date after this call.
        """
        record = make_record("planner", "run1", mean=0.85)
        await plane.submit_record(record)
        await plane.await_record_processed(record)

        state = plane.get_run_state("run1")
        assert state is not None
        assert len(state.records) == 1
        assert state.records[0] is record

    async def test_multiple_sequential_records(self, plane: ConfidencePlane):
        """Sequential submissions accumulate correctly."""
        records = [make_record(f"n{i}", "run1", mean=0.9) for i in range(4)]
        for r in records:
            await plane.submit_record(r)
            await plane.await_record_processed(r)

        state = plane.get_run_state("run1")
        assert len(state.records) == 4

    async def test_get_run_state_returns_none_for_unknown_run(self, plane: ConfidencePlane):
        """Unknown run_id returns None, not an empty state."""
        assert plane.get_run_state("nonexistent") is None

    async def test_await_unsubmitted_record_returns_immediately(self, plane: ConfidencePlane):
        """
        If await_record_processed() is called for a record that was never
        submitted, it should return immediately (no event registered → no wait).
        """
        r = make_record("ghost", "run1", mean=0.7)
        # No submit — the event dict has no entry for this record
        # Should return without hanging
        await asyncio.wait_for(plane.await_record_processed(r), timeout=0.5)


# ===========================================================================
# Concurrent submissions — paper §3.1
# ===========================================================================

class TestConcurrentSubmissions:

    async def test_concurrent_submissions_all_incorporated(self, plane: ConfidencePlane):
        """
        Records submitted concurrently from multiple 'nodes' (simulated with
        asyncio.gather) must ALL appear in RunConfidenceState.

        Paper §3.1: "The confidence plane must correctly accumulate records
        regardless of submission concurrency."
        """
        n = 20
        records = [make_record(f"node_{i}", "run_concurrent", mean=0.8) for i in range(n)]

        # Submit all concurrently
        await asyncio.gather(*[plane.submit_record(r) for r in records])

        # Wait for all to be processed
        await asyncio.gather(*[plane.await_record_processed(r) for r in records])

        state = plane.get_run_state("run_concurrent")
        assert state is not None
        assert len(state.records) == n

    async def test_concurrent_submissions_correct_cumulative_mean(self, plane: ConfidencePlane):
        """
        After concurrent submissions, cumulative_mean must be the product
        of all composite_means (within floating-point precision).
        """
        means = [0.9] * 5  # product = 0.9^5 ≈ 0.59049
        records = [make_record(f"n{i}", "run_cm", mean=m) for i, m in enumerate(means)]

        await asyncio.gather(*[plane.submit_record(r) for r in records])
        await asyncio.gather(*[plane.await_record_processed(r) for r in records])

        state = plane.get_run_state("run_cm")
        expected = 0.9 ** 5
        assert state.cumulative_mean == pytest.approx(expected)


# ===========================================================================
# Multiple run IDs — independent tracking
# ===========================================================================

class TestMultipleRuns:

    async def test_runs_tracked_independently(self, plane: ConfidencePlane):
        """
        Records for different run_ids must not contaminate each other.

        Paper §3.1: "The plane maintains independent state per run_id."
        """
        r_a = make_record("n1", "run_A", mean=0.9)
        r_b = make_record("n1", "run_B", mean=0.5)

        await asyncio.gather(plane.submit_record(r_a), plane.submit_record(r_b))
        await asyncio.gather(
            plane.await_record_processed(r_a),
            plane.await_record_processed(r_b),
        )

        state_a = plane.get_run_state("run_A")
        state_b = plane.get_run_state("run_B")

        assert state_a is not None
        assert state_b is not None
        assert len(state_a.records) == 1
        assert len(state_b.records) == 1

        # Values must not have crossed
        assert state_a.cumulative_mean == pytest.approx(0.9)
        assert state_b.cumulative_mean == pytest.approx(0.5)

    async def test_many_concurrent_runs(self, plane: ConfidencePlane):
        """
        Simulate many independent pipeline runs submitting concurrently.
        Each run must see only its own records.
        """
        n_runs = 10
        n_records_per_run = 5
        run_ids = [f"run_{i}" for i in range(n_runs)]
        mean_for_run = {rid: 0.5 + i * 0.04 for i, rid in enumerate(run_ids)}

        all_records = []
        for rid in run_ids:
            for j in range(n_records_per_run):
                all_records.append(make_record(f"n{j}", rid, mean=mean_for_run[rid]))

        await asyncio.gather(*[plane.submit_record(r) for r in all_records])
        await asyncio.gather(*[plane.await_record_processed(r) for r in all_records])

        for rid in run_ids:
            state = plane.get_run_state(rid)
            assert state is not None, f"missing state for {rid}"
            assert len(state.records) == n_records_per_run, (
                f"{rid}: expected {n_records_per_run} records, "
                f"got {len(state.records)}"
            )
            # All records in this run should have the same mean
            for rec in state.records:
                assert rec.composite_mean == pytest.approx(mean_for_run[rid])


# ===========================================================================
# query_gate() — flush + policy evaluation
# ===========================================================================

class TestQueryGate:

    async def test_query_gate_flushes_queue(self, make_plane_with_policies):
        """
        query_gate() must incorporate records submitted *before* the call,
        even if await_record_processed() was not called in between.

        This tests the flush guarantee: queue.join() waits for all pending
        items, so the gate sees a complete picture of the run.
        """
        policy = ThresholdGatePolicy(
            proceed_threshold=0.80,
            recover_threshold=0.50,
            checkpoint_node_id="start",
        )
        async with make_plane_with_policies({"gate1": policy}) as plane:
            records = [make_record(f"n{i}", "run1", mean=0.95) for i in range(3)]

            # Submit all, do NOT call await_record_processed
            await asyncio.gather(*[plane.submit_record(r) for r in records])

            # query_gate must flush before evaluating
            decision = await plane.query_gate("run1", "gate1")

        # cumulative_mean = 0.95^3 ≈ 0.857 > 0.80 → PROCEED
        assert decision.action == GateAction.PROCEED

    async def test_query_gate_passthrough_for_unknown_gate_id(self, make_plane_with_policies):
        """
        An unknown gate_id falls back to PassThroughPolicy → PROCEED.
        """
        async with make_plane_with_policies({}) as plane:
            r = make_record("n1", "run1", mean=0.3)
            await plane.submit_record(r)
            await plane.await_record_processed(r)
            decision = await plane.query_gate("run1", "unknown_gate")

        assert decision.action == GateAction.PROCEED

    async def test_query_gate_with_no_records_returns_proceed(self, make_plane_with_policies):
        """
        query_gate() on a run with no records returns PROCEED with explanation.
        This prevents a gate from incorrectly blocking a run that has just started.
        """
        policy = ThresholdGatePolicy(0.75, 0.55, "start")
        async with make_plane_with_policies({"g": policy}) as plane:
            decision = await plane.query_gate("empty_run", "g")

        assert decision.action == GateAction.PROCEED

    async def test_query_gate_reflects_all_submitted_records(self, make_plane_with_policies):
        """
        After submitting N records, query_gate's decision reflects all N.

        We use 5 records at 0.9 each (cumulative_mean ≈ 0.590 < 0.75)
        and verify the gate fires RECOVER (not PROCEED).
        """
        policy = ThresholdGatePolicy(
            proceed_threshold=0.75,
            recover_threshold=0.50,
            checkpoint_node_id="planner",
        )
        async with make_plane_with_policies({"gate_main": policy}) as plane:
            for i in range(5):
                r = make_record(f"n{i}", "run1", mean=0.9, variance=0.004)
                await plane.submit_record(r)

            decision = await plane.query_gate("run1", "gate_main")

        # 0.9^5 ≈ 0.590 — between recover (0.50) and proceed (0.75) → RECOVER
        assert decision.action == GateAction.RECOVER
        assert decision.checkpoint_node_id == "planner"

    async def test_query_gate_terminate_below_recover_threshold(self, make_plane_with_policies):
        """
        cumulative_mean below recover_threshold → TERMINATE with trace.
        """
        policy = ThresholdGatePolicy(
            proceed_threshold=0.75,
            recover_threshold=0.55,
            checkpoint_node_id="planner",
        )
        async with make_plane_with_policies({"g": policy}) as plane:
            # 0.8^5 ≈ 0.328 < 0.55 → TERMINATE
            for i in range(5):
                r = make_record(f"n{i}", "run1", mean=0.8, variance=0.004)
                await plane.submit_record(r)
            decision = await plane.query_gate("run1", "g")

        assert decision.action == GateAction.TERMINATE
        assert decision.confidence_trace is not None
        assert len(decision.confidence_trace) == 5


# ===========================================================================
# await_record_processed() ordering guarantee
# ===========================================================================

class TestAwaitRecordProcessedOrdering:

    async def test_state_is_updated_before_event_fires(self, plane: ConfidencePlane):
        """
        After await_record_processed() returns, the record MUST be in
        RunConfidenceState.  We cannot easily prove the negative (that it
        was *not* there before), but we can verify the positive guarantee.
        """
        record = make_record("drafter", "run1", mean=0.88)
        await plane.submit_record(record)
        await plane.await_record_processed(record)

        state = plane.get_run_state("run1")
        assert state is not None
        # The exact record object is in the list (identity check)
        assert any(r is record for r in state.records)

    async def test_multiple_records_ordering(self, plane: ConfidencePlane):
        """
        After awaiting N records, all N are in the state.
        """
        records = [make_record(f"n{i}", "run1", mean=0.8) for i in range(6)]

        for r in records:
            await plane.submit_record(r)

        # Await in a different order than submission
        for r in reversed(records):
            await plane.await_record_processed(r)

        state = plane.get_run_state("run1")
        assert len(state.records) == 6
