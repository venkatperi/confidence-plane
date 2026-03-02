"""
tests/test_policies.py
=======================
Tests for GatePolicy implementations.

All policy tests are synchronous — policies are pure functions of RunConfidenceState
with no async I/O.

Paper §4 coverage
------------------
PassThroughPolicy   — always PROCEED (baseline / Run 1)
ThresholdGatePolicy — three-tier thresholds + high-variance override (Run 2)
"""

from __future__ import annotations

import pytest

from confidence_plane.policies import (
    GateAction,
    GateDecision,
    PassThroughPolicy,
    ThresholdGatePolicy,
)
from confidence_plane.records import RunConfidenceState
from tests.conftest import make_record, make_state


# ===========================================================================
# Helpers
# ===========================================================================

def _policy(
    proceed: float = 0.75,
    recover: float = 0.55,
    checkpoint: str = "planner",
    require_no_high_var: bool = True,
) -> ThresholdGatePolicy:
    return ThresholdGatePolicy(
        proceed_threshold=proceed,
        recover_threshold=recover,
        checkpoint_node_id=checkpoint,
        require_no_high_variance=require_no_high_var,
    )


# ===========================================================================
# PassThroughPolicy
# ===========================================================================

class TestPassThroughPolicy:

    def test_always_proceeds(self):
        state = make_state("r1", [(0.1, 0.04)])  # very low confidence
        decision = PassThroughPolicy().evaluate(state)
        assert decision.action == GateAction.PROCEED

    def test_proceeds_on_empty_state(self):
        state = RunConfidenceState(run_id="r1")
        decision = PassThroughPolicy().evaluate(state)
        assert decision.action == GateAction.PROCEED

    def test_no_trace_on_proceed(self):
        state = make_state("r1", [(0.5, 0.004)])
        decision = PassThroughPolicy().evaluate(state)
        assert decision.confidence_trace is None

    def test_reason_mentions_passthrough(self):
        state = make_state("r1", [(0.5, 0.004)])
        decision = PassThroughPolicy().evaluate(state)
        assert "PassThrough" in decision.reason or "passthrough" in decision.reason.lower()


# ===========================================================================
# ThresholdGatePolicy — construction guard
# ===========================================================================

class TestThresholdGatePolicyConstruction:

    def test_invalid_threshold_order_raises(self):
        """recover_threshold must be strictly less than proceed_threshold."""
        with pytest.raises(ValueError, match="recover_threshold"):
            ThresholdGatePolicy(proceed_threshold=0.5, recover_threshold=0.7)

    def test_equal_thresholds_raises(self):
        with pytest.raises(ValueError, match="recover_threshold"):
            ThresholdGatePolicy(proceed_threshold=0.6, recover_threshold=0.6)


# ===========================================================================
# ThresholdGatePolicy — PROCEED
# ===========================================================================

class TestThresholdGatePolicyProceed:

    def test_proceed_when_above_threshold(self):
        """
        cumulative_mean = 0.9 · 0.95 = 0.855 > 0.75  →  PROCEED

        Hand computation:
          product = 0.9 · 0.95 = 0.855
          0.855 > 0.75  →  PROCEED
        """
        state = make_state("r1", [(0.9, 0.004), (0.95, 0.004)])
        decision = _policy().evaluate(state)
        assert decision.action == GateAction.PROCEED

    def test_proceed_on_single_high_confidence_node(self):
        """Single node at 0.90 > threshold 0.75  →  PROCEED."""
        state = make_state("r1", [(0.90, 0.004)])
        decision = _policy().evaluate(state)
        assert decision.action == GateAction.PROCEED

    def test_proceed_has_no_checkpoint(self):
        """PROCEED decisions do not need a checkpoint (no backtracking needed)."""
        state = make_state("r1", [(0.9, 0.004)])
        decision = _policy().evaluate(state)
        assert decision.checkpoint_node_id is None

    def test_proceed_has_no_trace(self):
        """PROCEED decisions do not attach a confidence trace."""
        state = make_state("r1", [(0.9, 0.004)])
        decision = _policy().evaluate(state)
        assert decision.confidence_trace is None


# ===========================================================================
# ThresholdGatePolicy — RECOVER
# ===========================================================================

class TestThresholdGatePolicyRecover:

    def test_recover_between_thresholds(self):
        """
        Three nodes at 0.90:  0.9³ = 0.729
        0.55 < 0.729 < 0.75  →  RECOVER

        Hand computation:
          0.9 · 0.9 · 0.9 = 0.729
          recover_threshold (0.55) < 0.729 < proceed_threshold (0.75)  →  RECOVER
        """
        state = make_state("r1", [(0.9, 0.004)] * 3)  # cumulative ≈ 0.729
        decision = _policy().evaluate(state)
        assert decision.action == GateAction.RECOVER

    def test_recover_attaches_checkpoint(self):
        """RECOVER includes the checkpoint node for backtracking."""
        state = make_state("r1", [(0.9, 0.004)] * 3)
        decision = _policy(checkpoint="query_interpreter").evaluate(state)
        assert decision.checkpoint_node_id == "query_interpreter"

    def test_recover_attaches_confidence_trace(self):
        """RECOVER must include the confidence trace for diagnostic purposes."""
        state = make_state("r1", [(0.9, 0.004)] * 3)
        decision = _policy().evaluate(state)
        assert decision.confidence_trace is not None
        assert len(decision.confidence_trace) == 3

    def test_recover_trace_is_copy_not_reference(self):
        """
        The trace must be a snapshot — adding a record to the state after the
        gate decision must not change the trace.
        """
        state = make_state("r1", [(0.9, 0.004)] * 3)
        decision = _policy().evaluate(state)
        state.records.append(make_record("late", "r1", 0.9))
        assert len(decision.confidence_trace) == 3  # snapshot, not live reference

    def test_recover_reason_mentions_thresholds(self):
        state = make_state("r1", [(0.9, 0.004)] * 3)
        decision = _policy().evaluate(state)
        # Reason should communicate the relevant thresholds for debuggability
        assert "0.75" in decision.reason or "proceed" in decision.reason.lower()
        assert "0.55" in decision.reason or "recover" in decision.reason.lower()


# ===========================================================================
# ThresholdGatePolicy — TERMINATE (threshold)
# ===========================================================================

class TestThresholdGatePolicyTerminate:

    def test_terminate_below_recover_threshold(self):
        """
        Five nodes at 0.80:  0.8⁵ ≈ 0.328 < 0.55  →  TERMINATE

        Hand computation:
          0.8 · 0.8 · 0.8 · 0.8 · 0.8 = 0.32768
          0.32768 < recover_threshold (0.55)  →  TERMINATE
        """
        state = make_state("r1", [(0.8, 0.004)] * 5)
        decision = _policy().evaluate(state)
        assert decision.action == GateAction.TERMINATE

    def test_terminate_attaches_confidence_trace(self):
        """TERMINATE must include the full confidence trace as diagnostic."""
        state = make_state("r1", [(0.8, 0.004)] * 5)
        decision = _policy().evaluate(state)
        assert decision.confidence_trace is not None
        assert len(decision.confidence_trace) == 5

    def test_terminate_trace_is_snapshot(self):
        """Same snapshot guarantee as RECOVER."""
        state = make_state("r1", [(0.8, 0.004)] * 5)
        decision = _policy().evaluate(state)
        state.records.append(make_record("extra", "r1", 0.8))
        assert len(decision.confidence_trace) == 5

    def test_terminate_reason_mentions_threshold(self):
        state = make_state("r1", [(0.8, 0.004)] * 5)
        decision = _policy().evaluate(state)
        assert "0.55" in decision.reason or "recover" in decision.reason.lower()


# ===========================================================================
# ThresholdGatePolicy — TERMINATE (high-variance override)
# ===========================================================================

class TestHighVarianceOverride:

    def test_terminate_when_high_variance_and_require_flag(self):
        """
        A node with variance=0.04 (std=0.2 > 0.15) triggers TERMINATE via
        the high-variance override, regardless of composite score.

        Paper §4.2: "Uncertainty about uncertainty is itself a signal to stop."

        The composite_mean here would produce PROCEED under normal thresholds,
        but the high-variance override fires first.
        """
        state = RunConfidenceState(run_id="r1")
        # High confidence BUT high evaluator variance
        state.records.append(make_record("planner", "r1", mean=0.95, variance=0.04))
        # std=0.2 > 0.15  →  high_evaluator_variance=True

        policy = _policy(proceed=0.75, recover=0.55, require_no_high_var=True)
        decision = policy.evaluate(state)

        assert decision.action == GateAction.TERMINATE
        # Confirm it was the variance override, not the threshold
        assert "variance" in decision.reason.lower()

    def test_no_terminate_when_require_flag_false(self):
        """
        With require_no_high_variance=False, high evaluator variance does NOT
        force TERMINATE.  The score alone determines the action.
        """
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("planner", "r1", mean=0.95, variance=0.04))

        policy = _policy(proceed=0.75, recover=0.55, require_no_high_var=False)
        decision = policy.evaluate(state)

        # mean=0.95 > proceed_threshold=0.75 → PROCEED (variance check skipped)
        assert decision.action == GateAction.PROCEED

    def test_high_variance_override_attaches_trace(self):
        """
        TERMINATE via the high-variance path must still attach a confidence
        trace, because the trace is the primary diagnostic artifact.
        """
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("n1", "r1", mean=0.9, variance=0.004))
        state.records.append(make_record("n2", "r1", mean=0.9, variance=0.04))  # high var

        policy = _policy(require_no_high_var=True)
        decision = policy.evaluate(state)

        assert decision.action == GateAction.TERMINATE
        assert decision.confidence_trace is not None
        assert len(decision.confidence_trace) == 2

    def test_high_variance_override_mentions_flagged_node(self):
        """
        The TERMINATE reason should name the flagged node so an operator can
        identify which node's evaluator is miscalibrated.
        """
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("bad_evaluator_node", "r1", 0.9, variance=0.04))

        policy = _policy(require_no_high_var=True)
        decision = policy.evaluate(state)

        assert "bad_evaluator_node" in decision.reason

    def test_multiple_high_variance_nodes_all_mentioned(self):
        """All flagged node_ids should appear in the reason."""
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("flagged_A", "r1", 0.9, variance=0.04))
        state.records.append(make_record("flagged_B", "r1", 0.9, variance=0.04))

        policy = _policy(require_no_high_var=True)
        decision = policy.evaluate(state)

        assert "flagged_A" in decision.reason
        assert "flagged_B" in decision.reason


# ===========================================================================
# Edge cases and boundary conditions
# ===========================================================================

class TestEdgeCases:

    def test_proceed_exactly_at_threshold_boundary(self):
        """
        Edge: cumulative_mean exactly equals proceed_threshold.
        Policy uses strict >; exactly AT the threshold is NOT PROCEED.
        """
        # We need a state where cumulative_mean == 0.75 exactly.
        # Use a single record with mean=0.75 and zero variance.
        state = RunConfidenceState(run_id="r1")
        r = make_record("n1", "r1", mean=0.75, variance=0.004)
        state.records.append(r)
        # cumulative_mean = 0.75, proceed_threshold = 0.75
        # strict >: 0.75 > 0.75 is False → not PROCEED
        policy = _policy(proceed=0.75, recover=0.55)
        decision = policy.evaluate(state)
        assert decision.action != GateAction.PROCEED

    def test_empty_state_produces_proceed(self):
        """
        Empty RunConfidenceState → cumulative_mean=1.0 > any sensible
        proceed_threshold → PROCEED (no evidence of failure).
        """
        state = RunConfidenceState(run_id="r1")
        policy = _policy(proceed=0.75, recover=0.55)
        decision = policy.evaluate(state)
        assert decision.action == GateAction.PROCEED

    def test_decision_has_non_empty_explanation(self):
        """All decisions must include a human-readable explanation."""
        for state_data, expected_action in [
            ([(0.95, 0.004)], GateAction.PROCEED),
            ([(0.9, 0.004)] * 3, GateAction.RECOVER),   # ≈ 0.729
            ([(0.8, 0.004)] * 5, GateAction.TERMINATE),  # ≈ 0.328
        ]:
            state = make_state("r1", state_data)
            decision = _policy().evaluate(state)
            assert decision.action == expected_action
            assert len(decision.explanation) > 0, (
                f"Empty explanation for {expected_action}"
            )
