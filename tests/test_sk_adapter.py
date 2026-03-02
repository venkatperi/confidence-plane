"""
tests/test_sk_adapter.py
=========================
Tests for the Semantic Kernel adapter layer.

These tests do NOT require semantic-kernel to be installed.  The adapter
has a no-op stub for the @kernel_function decorator that keeps the function
interface intact.  All behavioral properties are verifiable without SK.

What we test
------------
confidence_tracked():
  - original output is returned unchanged
  - node_id / run_id are stamped correctly on the record
  - after the call, the record is in RunConfidenceState
  - async evaluators are awaited, sync evaluators are called
  - run_id kwarg is intercepted and NOT forwarded to the underlying function
  - evaluator receives (output, run_id) as positional arguments
  - exceptions from the underlying function propagate without submitting a record

ConfidenceGatePlugin:
  - __init__ registers policies with the plane
  - check_gate() returns valid JSON
  - JSON action matches what the plane's policy decides
  - checkpoint_node_id is in the JSON for RECOVER decisions
  - has_trace / trace_length reflect the confidence_trace

Paper §3.1 / §4.1 coverage.
"""

from __future__ import annotations

import json

import pytest

from confidence_plane.adapters.semantic_kernel import (
    ConfidenceGatePlugin,
    confidence_tracked,
)
from confidence_plane.collector import ConfidencePlane
from confidence_plane.policies import GateAction, ThresholdGatePolicy
from confidence_plane.records import (
    ConfidenceRecord,
    DimensionScore,
    EvalMethodology,
)
from tests.conftest import make_record, make_state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def simple_evaluator(output: str, run_id: str) -> ConfidenceRecord:
    """Sync evaluator: returns a record with a single dimension scored at 0.9."""
    dim = DimensionScore(
        dimension="quality",
        mean=0.9,
        variance=0.004,
        weight=1.0,
        methodology=EvalMethodology.LLM_JUDGE,
    )
    record = ConfidenceRecord(
        node_id="placeholder",   # will be overwritten by the decorator
        run_id=run_id,
        dimension_scores=[dim],
    )
    record.compute_composite()
    return record


async def async_evaluator(output: str, run_id: str) -> ConfidenceRecord:
    """Async evaluator: same as simple_evaluator but awaitable."""
    return simple_evaluator(output, run_id)


def low_confidence_evaluator(output: str, run_id: str) -> ConfidenceRecord:
    """Returns a record with mean=0.4 (will trigger RECOVER/TERMINATE)."""
    dim = DimensionScore("quality", 0.4, 0.004, 1.0, EvalMethodology.LLM_JUDGE)
    record = ConfidenceRecord("placeholder", run_id, dimension_scores=[dim])
    record.compute_composite()
    return record


def capturing_evaluator(calls: list) -> callable:
    """
    Returns an evaluator that appends (output, run_id) to `calls`.
    Allows tests to verify what arguments the evaluator received.
    """
    def evaluator(output: Any, run_id: str) -> ConfidenceRecord:  # type: ignore[name-defined]
        calls.append((output, run_id))
        return simple_evaluator(output, run_id)
    return evaluator


# ---------------------------------------------------------------------------
# confidence_tracked — basic behaviour
# ---------------------------------------------------------------------------

class TestConfidenceTrackedOutput:

    async def test_returns_original_output(self, plane: ConfidencePlane):
        """The decorator must not alter the return value of the wrapped function."""

        async def my_node(query: str) -> str:
            return f"result:{query}"

        wrapped = confidence_tracked("n1", plane, simple_evaluator)(my_node)
        result  = await wrapped("hello", run_id="r1")

        assert result == "result:hello"

    async def test_returns_none_output(self, plane: ConfidencePlane):
        """Works correctly when the underlying function returns None."""

        async def noop(x: int) -> None:
            return None

        wrapped = confidence_tracked("n1", plane, simple_evaluator)(noop)
        result  = await wrapped(42, run_id="r1")
        assert result is None

    async def test_non_string_output_passed_through(self, plane: ConfidencePlane):
        """Output can be any type — dict, list, custom object."""

        async def dict_node() -> dict:
            return {"key": "value", "score": 0.95}

        wrapped = confidence_tracked("n1", plane, simple_evaluator)(dict_node)
        result  = await wrapped(run_id="r1")
        assert result == {"key": "value", "score": 0.95}

    async def test_decorator_syntax(self, plane: ConfidencePlane):
        """Verify the decorator can be applied with @ syntax."""

        @confidence_tracked("planner", plane, simple_evaluator)
        async def interpret(query: str) -> str:
            return f"plan:{query}"

        result = await interpret("test question", run_id="run-42")
        assert result == "plan:test question"


# ---------------------------------------------------------------------------
# confidence_tracked — record stamping
# ---------------------------------------------------------------------------

class TestConfidenceTrackedRecord:

    async def test_node_id_stamped_from_decorator(self, plane: ConfidencePlane):
        """
        node_id on the submitted record must equal the node_id given to
        confidence_tracked, regardless of what the evaluator sets.

        Paper §3.1: "The decorator owns node identity; the evaluator owns
        dimension scores."
        """

        @confidence_tracked("authoritative_node", plane, simple_evaluator)
        async def node(x: str) -> str:
            return x

        await node("input", run_id="r1")

        state = plane.get_run_state("r1")
        assert state is not None
        assert state.records[0].node_id == "authoritative_node"

    async def test_run_id_stamped_from_kwarg(self, plane: ConfidencePlane):
        """run_id on the record must match the run_id kwarg passed to the call."""

        @confidence_tracked("n1", plane, simple_evaluator)
        async def node(x: str) -> str:
            return x

        await node("input", run_id="my-specific-run")

        state = plane.get_run_state("my-specific-run")
        assert state is not None
        assert state.records[0].run_id == "my-specific-run"

    async def test_record_in_state_after_call(self, plane: ConfidencePlane):
        """
        After the wrapped function returns, the record is guaranteed to be in
        RunConfidenceState (await_record_processed was called before return).
        """

        @confidence_tracked("drafter", plane, simple_evaluator)
        async def draft(section: str) -> str:
            return f"draft of {section}"

        await draft("introduction", run_id="r1")

        state = plane.get_run_state("r1")
        assert state is not None
        assert len(state.records) == 1
        assert state.records[0].node_id == "drafter"

    async def test_multiple_nodes_accumulate_in_order(self, plane: ConfidencePlane):
        """Three sequential wrapped calls accumulate three records in order."""

        @confidence_tracked("step_a", plane, simple_evaluator)
        async def step_a(x: str) -> str:
            return x

        @confidence_tracked("step_b", plane, simple_evaluator)
        async def step_b(x: str) -> str:
            return x

        @confidence_tracked("step_c", plane, simple_evaluator)
        async def step_c(x: str) -> str:
            return x

        await step_a("x", run_id="r1")
        await step_b("x", run_id="r1")
        await step_c("x", run_id="r1")

        state = plane.get_run_state("r1")
        assert [r.node_id for r in state.records] == ["step_a", "step_b", "step_c"]


# ---------------------------------------------------------------------------
# confidence_tracked — run_id threading
# ---------------------------------------------------------------------------

class TestRunIdThreading:

    async def test_run_id_not_forwarded_to_underlying_function(
        self, plane: ConfidencePlane
    ):
        """
        run_id must be intercepted by the wrapper and NOT passed to the
        underlying function.  If it were forwarded, functions that don't
        accept run_id would raise TypeError.

        Paper §3.1: "The underlying function is unaware of the confidence plane."
        """
        received_kwargs: list[dict] = []

        async def strict_function(query: str) -> str:
            # If run_id were forwarded here, Python would raise TypeError
            # (unexpected keyword argument).  The test passing proves it wasn't.
            return f"answer:{query}"

        wrapped = confidence_tracked("n1", plane, simple_evaluator)(strict_function)

        # This must not raise TypeError
        result = await wrapped("my query", run_id="r1")
        assert result == "answer:my query"

    async def test_evaluator_receives_correct_run_id(self, plane: ConfidencePlane):
        """The evaluator's run_id argument must match the wrapper's run_id kwarg."""
        calls: list = []

        @confidence_tracked("n1", plane, capturing_evaluator(calls))
        async def node(x: str) -> str:
            return x

        await node("output_value", run_id="pipeline-run-007")

        assert len(calls) == 1
        _, received_run_id = calls[0]
        assert received_run_id == "pipeline-run-007"

    async def test_evaluator_receives_correct_output(self, plane: ConfidencePlane):
        """The evaluator's first argument must be the function's return value."""
        calls: list = []

        @confidence_tracked("n1", plane, capturing_evaluator(calls))
        async def node() -> dict:
            return {"content": "the section text", "word_count": 42}

        await node(run_id="r1")

        assert len(calls) == 1
        received_output, _ = calls[0]
        assert received_output == {"content": "the section text", "word_count": 42}

    async def test_default_run_id_when_not_provided(self, plane: ConfidencePlane):
        """If run_id is not passed, the default 'default_run' is used."""

        @confidence_tracked("n1", plane, simple_evaluator)
        async def node() -> str:
            return "output"

        await node()  # no run_id kwarg

        state = plane.get_run_state("default_run")
        assert state is not None
        assert len(state.records) == 1


# ---------------------------------------------------------------------------
# confidence_tracked — async evaluator
# ---------------------------------------------------------------------------

class TestAsyncEvaluator:

    async def test_async_evaluator_is_awaited(self, plane: ConfidencePlane):
        """
        An async evaluator must be awaited (not called synchronously).
        We verify this by using an async evaluator and checking the record
        appears in state — if it weren't awaited, the record would be a
        coroutine object, not a ConfidenceRecord.
        """

        @confidence_tracked("n1", plane, async_evaluator)
        async def node(x: str) -> str:
            return x

        await node("test", run_id="r1")

        state = plane.get_run_state("r1")
        assert state is not None
        assert isinstance(state.records[0], ConfidenceRecord)
        assert state.records[0].composite_mean == pytest.approx(0.9)

    async def test_sync_and_async_evaluators_produce_same_state(
        self, plane: ConfidencePlane
    ):
        """Sync and async evaluators should produce equivalent records."""

        @confidence_tracked("sync_node", plane, simple_evaluator)
        async def sync_wrapped() -> str:
            return "output"

        @confidence_tracked("async_node", plane, async_evaluator)
        async def async_wrapped() -> str:
            return "output"

        await sync_wrapped(run_id="r1")
        await async_wrapped(run_id="r1")

        state = plane.get_run_state("r1")
        assert len(state.records) == 2
        assert state.records[0].composite_mean == pytest.approx(
            state.records[1].composite_mean
        )


# ---------------------------------------------------------------------------
# confidence_tracked — exception safety
# ---------------------------------------------------------------------------

class TestExceptionSafety:

    async def test_exception_propagates_without_submitting_record(
        self, plane: ConfidencePlane
    ):
        """
        If the underlying function raises, the exception propagates and no
        confidence record is submitted.

        A failed node cannot self-evaluate.
        """

        @confidence_tracked("failing_node", plane, simple_evaluator)
        async def broken_node() -> str:
            raise ValueError("retrieval failed")

        with pytest.raises(ValueError, match="retrieval failed"):
            await broken_node(run_id="r1")

        state = plane.get_run_state("r1")
        assert state is None  # no records submitted

    async def test_exception_does_not_affect_other_runs(
        self, plane: ConfidencePlane
    ):
        """
        An exception in one run must not contaminate records for a different run.
        """

        @confidence_tracked("n1", plane, simple_evaluator)
        async def node(fail: bool = False) -> str:
            if fail:
                raise RuntimeError("boom")
            return "ok"

        await node(fail=False, run_id="good_run")

        with pytest.raises(RuntimeError):
            await node(fail=True, run_id="bad_run")

        good_state = plane.get_run_state("good_run")
        bad_state  = plane.get_run_state("bad_run")

        assert good_state is not None
        assert len(good_state.records) == 1
        assert bad_state is None


# ---------------------------------------------------------------------------
# ConfidenceGatePlugin — registration
# ---------------------------------------------------------------------------

class TestGatePluginRegistration:

    async def test_policies_registered_with_plane(self, make_plane_with_policies):
        """
        Policies passed to ConfidenceGatePlugin.__init__ must be reachable
        via plane.query_gate() — i.e., they must be registered with the plane.
        """
        async with make_plane_with_policies({}) as plane:
            policy = ThresholdGatePolicy(0.75, 0.55, "planner")
            _plugin = ConfidenceGatePlugin(plane, {"my_gate": policy})

            # Submit a high-confidence record so PROCEED fires
            r = make_record("n1", "r1", mean=0.95, variance=0.004)
            await plane.submit_record(r)
            await plane.await_record_processed(r)

            decision = await plane.query_gate("r1", "my_gate")
            assert decision.action == GateAction.PROCEED

    async def test_multiple_policies_registered(self, make_plane_with_policies):
        """Each gate_id maps independently to its policy."""
        async with make_plane_with_policies({}) as plane:
            ConfidenceGatePlugin(
                plane,
                {
                    "gate_a": ThresholdGatePolicy(0.80, 0.60, "a"),
                    "gate_b": ThresholdGatePolicy(0.70, 0.50, "b"),
                },
            )
            assert "gate_a" in plane._policies
            assert "gate_b" in plane._policies
            assert plane._policies["gate_a"].proceed_threshold == 0.80
            assert plane._policies["gate_b"].proceed_threshold == 0.70


# ---------------------------------------------------------------------------
# ConfidenceGatePlugin — check_gate JSON output
# ---------------------------------------------------------------------------

class TestCheckGateJson:

    async def _run_gate(
        self,
        run_id: str,
        gate_id: str,
        records_mean: float,
        n_records: int,
        proceed: float,
        recover: float,
        checkpoint: str = "planner",
    ) -> dict:
        """Helper: submit records, call check_gate, return parsed JSON."""
        plane = ConfidencePlane()
        await plane.start()
        try:
            policy = ThresholdGatePolicy(proceed, recover, checkpoint)
            plugin = ConfidenceGatePlugin(plane, {gate_id: policy})

            for i in range(n_records):
                r = make_record(f"n{i}", run_id, mean=records_mean, variance=0.004)
                await plane.submit_record(r)
            await plane.query_gate(run_id, gate_id)  # flush

            result_str = await plugin.check_gate(run_id=run_id, gate_id=gate_id)
        finally:
            await plane.stop()

        return json.loads(result_str)

    async def test_returns_valid_json_string(self):
        """check_gate must return a string parseable as JSON."""
        plane = ConfidencePlane()
        await plane.start()
        plugin = ConfidenceGatePlugin(
            plane,
            {"g": ThresholdGatePolicy(0.75, 0.55, "start")},
        )
        r = make_record("n1", "r1", mean=0.95)
        await plane.submit_record(r)
        await plane.await_record_processed(r)

        result = await plugin.check_gate(run_id="r1", gate_id="g")
        await plane.stop()

        assert isinstance(result, str)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)

    async def test_json_contains_required_keys(self):
        """check_gate JSON must include all required keys."""
        plane = ConfidencePlane()
        await plane.start()
        plugin = ConfidenceGatePlugin(
            plane, {"g": ThresholdGatePolicy(0.75, 0.55, "start")}
        )
        r = make_record("n1", "r1", mean=0.95)
        await plane.submit_record(r)
        await plane.await_record_processed(r)
        result = json.loads(await plugin.check_gate(run_id="r1", gate_id="g"))
        await plane.stop()

        required_keys = {
            "action", "reason", "checkpoint_node_id", "explanation",
            "has_trace", "trace_length",
        }
        assert required_keys.issubset(result.keys())

    async def test_proceed_action_in_json(self):
        """High-confidence records → action='proceed' in JSON."""
        result = await self._run_gate(
            "r1", "g", records_mean=0.95, n_records=2,
            proceed=0.75, recover=0.55
        )
        # 0.95^2 ≈ 0.9025 > 0.75 → proceed
        assert result["action"] == "proceed"

    async def test_recover_action_in_json(self):
        """
        Three records at 0.90:  0.9³ ≈ 0.729 (between 0.55 and 0.75) → recover
        """
        result = await self._run_gate(
            "r1", "g", records_mean=0.9, n_records=3,
            proceed=0.75, recover=0.55, checkpoint="query_interpreter"
        )
        assert result["action"] == "recover"

    async def test_checkpoint_node_id_present_for_recover(self):
        """RECOVER JSON must include checkpoint_node_id."""
        result = await self._run_gate(
            "r1", "g", records_mean=0.9, n_records=3,
            proceed=0.75, recover=0.55, checkpoint="query_interpreter"
        )
        assert result["checkpoint_node_id"] == "query_interpreter"

    async def test_checkpoint_node_id_null_for_proceed(self):
        """PROCEED JSON must have checkpoint_node_id=null (no backtracking needed)."""
        result = await self._run_gate(
            "r1", "g", records_mean=0.95, n_records=2,
            proceed=0.75, recover=0.55, checkpoint="query_interpreter"
        )
        assert result["action"] == "proceed"
        assert result["checkpoint_node_id"] is None

    async def test_terminate_has_trace(self):
        """
        TERMINATE JSON: has_trace=true, trace_length matches submitted records.
        Five records at 0.8:  0.8^5 ≈ 0.328 < 0.55 → terminate
        """
        result = await self._run_gate(
            "r1", "g", records_mean=0.8, n_records=5,
            proceed=0.75, recover=0.55
        )
        assert result["action"] == "terminate"
        assert result["has_trace"] is True
        assert result["trace_length"] == 5

    async def test_proceed_has_no_trace(self):
        """PROCEED JSON: has_trace=false (no diagnostic trace needed)."""
        result = await self._run_gate(
            "r1", "g", records_mean=0.95, n_records=2,
            proceed=0.75, recover=0.55
        )
        assert result["action"] == "proceed"
        assert result["has_trace"] is False
        assert result["trace_length"] == 0

    async def test_action_values_are_strings(self):
        """
        GateAction enum values must be serialised as strings, not as
        GateAction objects (JSON does not understand Python enums).
        """
        for mean, n, expected in [
            (0.95, 2, "proceed"),
            (0.90, 3, "recover"),
            (0.80, 5, "terminate"),
        ]:
            result = await self._run_gate(
                f"r_{expected}", "g", records_mean=mean, n_records=n,
                proceed=0.75, recover=0.55
            )
            assert isinstance(result["action"], str), (
                f"action should be a string, got {type(result['action'])}"
            )
            assert result["action"] == expected


# ---------------------------------------------------------------------------
# Integration: confidence_tracked + ConfidenceGatePlugin together
# ---------------------------------------------------------------------------

class TestIntegration:

    async def test_wrapped_nodes_feed_gate_decision(self, make_plane_with_policies):
        """
        End-to-end: wrap three functions with confidence_tracked, run them,
        then query the gate.  The gate decision should reflect the accumulated
        records from all three nodes.

        This is the simplest possible version of the demo scenario.
        """
        async with make_plane_with_policies({}) as plane:
            policy = ThresholdGatePolicy(
                proceed_threshold=0.80,
                recover_threshold=0.55,
                checkpoint_node_id="step_a",
            )
            plugin = ConfidenceGatePlugin(plane, {"main_gate": policy})

            @confidence_tracked("step_a", plane, simple_evaluator)  # mean=0.9
            async def step_a(x: str) -> str:
                return x

            @confidence_tracked("step_b", plane, simple_evaluator)  # mean=0.9
            async def step_b(x: str) -> str:
                return x

            @confidence_tracked("step_c", plane, simple_evaluator)  # mean=0.9
            async def step_c(x: str) -> str:
                return x

            await step_a("x", run_id="r1")
            await step_b("x", run_id="r1")
            await step_c("x", run_id="r1")

            # cumulative_mean = 0.9^3 ≈ 0.729 → between 0.55 and 0.80 → RECOVER
            result = json.loads(
                await plugin.check_gate(run_id="r1", gate_id="main_gate")
            )

        assert result["action"] == "recover"
        assert result["checkpoint_node_id"] == "step_a"

    async def test_high_variance_node_triggers_terminate_gate(
        self, make_plane_with_policies
    ):
        """
        A node that produces high evaluator variance triggers TERMINATE,
        even if composite_mean looks fine.

        This is the paper's core failure mode: a planner scores well on
        composite_mean but has ambiguous rubric scoring (high variance),
        which is caught by require_no_high_variance=True.
        """

        def high_variance_evaluator(output: str, run_id: str) -> ConfidenceRecord:
            """Evaluator that returns high composite_mean but high variance."""
            dim = DimensionScore(
                "assumption_explicitness",
                mean=0.90,
                variance=0.04,   # std=0.2 > 0.15 → high_evaluator_variance=True
                weight=1.0,
                methodology=EvalMethodology.LLM_JUDGE,
            )
            record = ConfidenceRecord("placeholder", run_id, dimension_scores=[dim])
            record.compute_composite()
            return record

        async with make_plane_with_policies({}) as plane:
            policy = ThresholdGatePolicy(
                proceed_threshold=0.75,
                recover_threshold=0.55,
                checkpoint_node_id="planner",
                require_no_high_variance=True,
            )
            plugin = ConfidenceGatePlugin(plane, {"planning_gate": policy})

            @confidence_tracked("planner", plane, high_variance_evaluator)
            async def planner(query: str) -> str:
                return "plan"

            await planner("research question", run_id="r1")

            result = json.loads(
                await plugin.check_gate(run_id="r1", gate_id="planning_gate")
            )

        # high_evaluator_variance=True → TERMINATE regardless of composite_mean=0.9
        assert result["action"] == "terminate"
        assert result["has_trace"] is True
