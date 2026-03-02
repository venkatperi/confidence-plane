"""
confidence_plane/policies.py
==============================
Gate policies and decisions.

A GatePolicy is a pure function: given a RunConfidenceState, it returns a
GateDecision.  The ConfidencePlane calls the relevant policy when a gate
node queries it; the policy has no side-effects and no awareness of the
orchestrator or the queue.

Paper §4:  "Gate policies are stateless decision functions applied to the
accumulated RunConfidenceState at synchronization points."

Design note: policies live in the framework-agnostic core.  The SK adapter
(confidence_plane/adapters/semantic_kernel.py) is the only code that knows
about Semantic Kernel; it calls query_gate() which calls a policy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .records import ConfidenceRecord, RunConfidenceState


# ---------------------------------------------------------------------------
# Gate action vocabulary
# ---------------------------------------------------------------------------

class GateAction(Enum):
    """
    The four possible outcomes of a gate evaluation.

    Paper §4, Table 1:
      PROCEED   — run confidence is sufficient; continue to next stage
      RETRY     — retry only the immediately preceding node (light intervention)
      RECOVER   — backtrack to checkpoint_node_id and re-run from there
      TERMINATE — confidence too low or evaluator variance too high to recover;
                  surface confidence_trace as diagnostic for the caller
    """
    PROCEED   = "proceed"
    RETRY     = "retry"
    RECOVER   = "recover"
    TERMINATE = "terminate"


# ---------------------------------------------------------------------------
# Gate decision
# ---------------------------------------------------------------------------

@dataclass
class GateDecision:
    """
    The structured result of a gate evaluation.

    checkpoint_node_id: relevant for RECOVER — identifies where to backtrack
    confidence_trace:   attached to RECOVER and TERMINATE so the caller can
                        inspect which nodes contributed to the failure
    explanation:        human-readable rationale (for demo output and audit logs)
    """
    action:               GateAction
    reason:               str
    checkpoint_node_id:   Optional[str]                 = None
    confidence_trace:     Optional[list[ConfidenceRecord]] = None
    explanation:          str                           = ""


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class GatePolicy(ABC):
    """
    All gate policies implement this interface.  The evaluate() method is
    called with the full RunConfidenceState at gate evaluation time (after
    the queue has been flushed and all upstream records are incorporated).
    """

    @abstractmethod
    def evaluate(self, state: RunConfidenceState) -> GateDecision:
        ...


# ---------------------------------------------------------------------------
# PassThrough — used for the Run 1 baseline in the demo
# ---------------------------------------------------------------------------

class PassThroughPolicy(GatePolicy):
    """
    A gate policy that always returns PROCEED.

    Used in Run 1 of the demo to represent a pipeline with no confidence
    plane: the gate exists structurally but never fires.  Comparing Run 1
    (PassThrough) to Run 2 (ThresholdGatePolicy) is the core demo scenario.
    """

    def evaluate(self, state: RunConfidenceState) -> GateDecision:
        return GateDecision(
            action=GateAction.PROCEED,
            reason="PassThrough: confidence plane monitoring disabled",
            explanation=(
                "No confidence gate applied.  Pipeline proceeds unconditionally.  "
                "Run 1 baseline — compare with ThresholdGatePolicy in Run 2."
            ),
        )


# ---------------------------------------------------------------------------
# ThresholdGatePolicy — the primary policy used in the demo
# ---------------------------------------------------------------------------

class ThresholdGatePolicy(GatePolicy):
    """
    Three-tier threshold policy with an optional high-variance override.

    Decision logic (paper §4.2):

      1. High-variance override (applied first):
         If require_no_high_variance=True and any upstream node has
         high_evaluator_variance=True → TERMINATE immediately.
         Rationale: "uncertainty about uncertainty" makes the composite
         scores untrustworthy as decision inputs.

      2. Threshold tiers (applied in descending order):
         cumulative_mean > proceed_threshold               → PROCEED
         recover_threshold < cumulative_mean ≤ proceed_threshold → RECOVER
         cumulative_mean ≤ recover_threshold               → TERMINATE

    Parameters
    ----------
    proceed_threshold : float
        Minimum cumulative_mean to proceed without intervention.
    recover_threshold : float
        Minimum cumulative_mean to attempt recovery.  Below this the
        run is terminated because recovery is unlikely to succeed.
    checkpoint_node_id : str, optional
        Node to backtrack to on RECOVER.  Passed through to GateDecision.
    require_no_high_variance : bool
        If True (default), any high_evaluator_variance flag causes TERMINATE
        regardless of the composite score.
    """

    def __init__(
        self,
        proceed_threshold:      float,
        recover_threshold:      float,
        checkpoint_node_id:     Optional[str] = None,
        require_no_high_variance: bool        = True,
    ) -> None:
        if recover_threshold >= proceed_threshold:
            raise ValueError(
                f"recover_threshold ({recover_threshold}) must be strictly less "
                f"than proceed_threshold ({proceed_threshold})"
            )
        self.proceed_threshold       = proceed_threshold
        self.recover_threshold       = recover_threshold
        self.checkpoint_node_id      = checkpoint_node_id
        self.require_no_high_variance = require_no_high_variance

    def evaluate(self, state: RunConfidenceState) -> GateDecision:
        high_variance_nodes = state.high_variance_flags

        # --- 1. High-variance override --------------------------------------
        if self.require_no_high_variance and high_variance_nodes:
            return GateDecision(
                action=GateAction.TERMINATE,
                reason=(
                    f"High evaluator variance at node(s): {high_variance_nodes}.  "
                    f"Composite scores are untrustworthy as gate inputs."
                ),
                checkpoint_node_id=self.checkpoint_node_id,
                confidence_trace=list(state.records),
                explanation=(
                    f"cumulative_mean={state.cumulative_mean:.4f} "
                    f"but evaluator variance exceeds threshold at: {high_variance_nodes}.  "
                    f"'Uncertainty about uncertainty' — terminating rather than acting "
                    f"on unreliable confidence estimates."
                ),
            )

        # --- 2. Threshold tiers --------------------------------------------
        mean             = state.cumulative_mean
        ci_lower, ci_upper = state.confidence_interval()
        ci_str           = f"95% CI [{ci_lower:.4f}, {ci_upper:.4f}]"

        if mean > self.proceed_threshold:
            return GateDecision(
                action=GateAction.PROCEED,
                reason=(
                    f"cumulative_mean={mean:.4f} > "
                    f"proceed_threshold={self.proceed_threshold}"
                ),
                explanation=(
                    f"Run confidence {mean:.4f} ({ci_str}) is sufficient to proceed."
                ),
            )

        if mean > self.recover_threshold:
            return GateDecision(
                action=GateAction.RECOVER,
                reason=(
                    f"cumulative_mean={mean:.4f} is between "
                    f"recover_threshold={self.recover_threshold} and "
                    f"proceed_threshold={self.proceed_threshold}"
                ),
                checkpoint_node_id=self.checkpoint_node_id,
                confidence_trace=list(state.records),
                explanation=(
                    f"Run confidence {mean:.4f} ({ci_str}) is below the proceed "
                    f"threshold.  Backtracking to checkpoint: {self.checkpoint_node_id}."
                ),
            )

        # Below recover_threshold
        return GateDecision(
            action=GateAction.TERMINATE,
            reason=(
                f"cumulative_mean={mean:.4f} ≤ "
                f"recover_threshold={self.recover_threshold}"
            ),
            confidence_trace=list(state.records),
            explanation=(
                f"Run confidence {mean:.4f} ({ci_str}) is too low to recover.  "
                f"Terminating with confidence trace attached."
            ),
        )
