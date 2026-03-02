"""
demo/pipeline.py
================
ResearchPipeline — async orchestrator for the four-node demo pipeline.

Topology
--------

    question
       │
   PlannerNode ──── submit_record ──►  ConfidencePlane
       │
   [Gate 1: query_interpreter_gate]
       │  TERMINATE → PipelineResult(terminated_at="gate_1")
       │  RECOVER   → retry planner (not implemented in demo; treated as TERMINATE)
       │  PROCEED   → continue
       │
   RetrievalNode ── submit_record ──► ConfidencePlane
       │
   DrafterNode ──── submit_record ──► ConfidencePlane
       │
   SynthesizerNode  submit_record ──► ConfidencePlane
       │
   [Gate 2: synthesizer_gate]
       │  TERMINATE → PipelineResult(terminated_at="gate_2")
       │  RECOVER   → checkpoint to DrafterNode (returned in result)
       │  PROCEED   → PipelineResult (complete)

Gate policies
-------------
The pipeline accepts arbitrary GatePolicy instances for each gate, so the
same pipeline class runs both demo scenarios:

  Run 1 — PassThroughPolicy at both gates (baseline; never intervenes)
  Run 2 — ThresholdGatePolicy at both gates (confidence-gated)

Gate 2 RECOVER: the pipeline does NOT re-run the drafter in the demo.  It
returns a result flagged with terminated_at="gate_2_recover" and
checkpoint_node_id from the GateDecision.  run_demo.py uses this to
illustrate that the synthesizer's output would be re-evaluated in
production.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from confidence_plane import (
    ConfidencePlane,
    GateAction,
    GateDecision,
    GatePolicy,
    PassThroughPolicy,
    ThresholdGatePolicy,
    TokenLedger,
)
from demo.nodes.drafter     import DrafterNode
from demo.nodes.planner     import PlannerNode
from demo.nodes.retrieval   import RetrievalNode
from demo.nodes.synthesizer import SynthesizerNode

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gate IDs
# ---------------------------------------------------------------------------

GATE_1 = "query_interpreter_gate"   # checked after PlannerNode
GATE_2 = "synthesizer_gate"          # checked after SynthesizerNode


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class NodeTrace:
    """Per-node confidence summary extracted from ConfidencePlane state."""
    node_id:               str
    composite_mean:        float
    composite_variance:    float
    high_evaluator_variance: bool
    dimension_scores:      dict[str, float]   # dim_name → mean


@dataclass
class PipelineResult:
    """
    Complete result of one pipeline run.

    Fields
    ------
    run_id         : pipeline run identifier
    question       : original research question
    elapsed_s      : wall-clock seconds from first node call to gate decision
    plan           : PlannerNode output (None if gate terminated before)
    retrieval      : RetrievalNode output (None if gate terminated before)
    draft          : DrafterNode output (None if gate terminated before)
    report         : SynthesizerNode output (None if gate terminated before)
    gate_1         : GateDecision at Gate 1
    gate_2         : GateDecision at Gate 2 (None if pipeline terminated at Gate 1)
    terminated_at  : "gate_1" | "gate_2" | "gate_2_recover" | None
    trace          : per-node NodeTrace list (in processing order)
    cumulative_mean: run-level cumulative confidence at end of pipeline
    ci_95          : 95% confidence interval on cumulative mean
    """
    run_id:          str
    question:        str
    elapsed_s:       float

    plan:            dict[str, Any] | None = None
    retrieval:       dict[str, Any] | None = None
    draft:           dict[str, Any] | None = None
    report:          dict[str, Any] | None = None

    gate_1:          GateDecision | None = None
    gate_2:          GateDecision | None = None
    terminated_at:   str | None = None

    trace:           list[NodeTrace] = field(default_factory=list)
    cumulative_mean: float = 0.0
    ci_95:           tuple[float, float] = (0.0, 0.0)
    token_ledger:    TokenLedger | None = None

    @property
    def completed(self) -> bool:
        return self.terminated_at is None

    @property
    def intervention(self) -> str:
        """Human-readable description of what happened at the gate(s)."""
        if self.terminated_at == "gate_1":
            return f"TERMINATED at Gate 1 — {self.gate_1.reason}"
        if self.terminated_at == "gate_2":
            return f"TERMINATED at Gate 2 — {self.gate_2.reason}"
        if self.terminated_at == "gate_2_recover":
            return f"RECOVER at Gate 2 → checkpoint: {self.gate_2.checkpoint_node_id}"
        return "PROCEED (no intervention)"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class ResearchPipeline:
    """
    Orchestrates the four demo nodes with two confidence gates.

    Parameters
    ----------
    plane : ConfidencePlane
        Must be started before calling run().
    gate_policy_1 : GatePolicy
        Policy evaluated at Gate 1 (after PlannerNode).
    gate_policy_2 : GatePolicy
        Policy evaluated at Gate 2 (after SynthesizerNode).
    mock_mode : bool
        Propagated to all nodes.
    planner_quality : "good" | "bad"
        Controls mock planner output quality.
    drafter_quality : "good" | "bad"
        Controls mock drafter output quality.
    synth_quality : "good" | "bad"
        Controls mock synthesizer output quality.
    """

    def __init__(
        self,
        plane: ConfidencePlane,
        *,
        gate_policy_1: GatePolicy | None = None,
        gate_policy_2: GatePolicy | None = None,
        mock_mode: bool = True,
        planner_quality: str = "good",
        drafter_quality: str = "good",
        synth_quality: str = "good",
    ) -> None:
        self._plane = plane
        self._mock_mode = mock_mode

        # One ledger per pipeline instance — accumulates across the whole run
        self._ledger = TokenLedger()

        # Register gate policies with the plane
        plane.register_policy(GATE_1, gate_policy_1 or PassThroughPolicy())
        plane.register_policy(GATE_2, gate_policy_2 or PassThroughPolicy())

        # Instantiate nodes (all share the same ledger)
        self._planner   = PlannerNode(
            plane, mock_mode=mock_mode, mock_quality=planner_quality,
            token_ledger=self._ledger,
        )
        self._retrieval = RetrievalNode(plane, mock_mode=mock_mode)
        self._drafter   = DrafterNode(
            plane, mock_mode=mock_mode, mock_quality=drafter_quality,
            token_ledger=self._ledger,
        )
        self._synth     = SynthesizerNode(
            plane, mock_mode=mock_mode, mock_quality=synth_quality,
            token_ledger=self._ledger,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    async def run(self, question: str, run_id: str) -> PipelineResult:
        """
        Execute the pipeline for one research question.

        Returns a PipelineResult whether or not the pipeline completed —
        the `terminated_at` field indicates where (and why) it stopped.
        """
        t0 = time.perf_counter()
        result = PipelineResult(run_id=run_id, question=question, elapsed_s=0.0)

        # ── Node 1: Planner ──────────────────────────────────────────────
        log.info("[%s] Running PlannerNode…", run_id)
        plan = await self._planner.run(question, run_id=run_id)
        result.plan = plan

        # ── Gate 1 ───────────────────────────────────────────────────────
        gate_1 = await self._plane.query_gate(run_id, GATE_1)
        result.gate_1 = gate_1
        log.info("[%s] Gate 1: %s — %s", run_id, gate_1.action.value, gate_1.reason)

        if gate_1.action in (GateAction.TERMINATE, GateAction.RETRY):
            result.terminated_at = "gate_1"
            return self._finalise(result, t0)

        if gate_1.action == GateAction.RECOVER:
            # Demo: treat RECOVER at Gate 1 as TERMINATE (re-planning not implemented)
            log.warning("[%s] Gate 1 RECOVER → treating as TERMINATE in demo", run_id)
            result.terminated_at = "gate_1"
            return self._finalise(result, t0)

        # ── Node 2: Retrieval ─────────────────────────────────────────────
        log.info("[%s] Running RetrievalNode…", run_id)
        retrieval_result = await self._retrieval.run(plan, run_id=run_id)
        result.retrieval = retrieval_result

        # ── Node 3: Drafter ───────────────────────────────────────────────
        log.info("[%s] Running DrafterNode…", run_id)
        draft_result = await self._drafter.run(
            retrieval_result, question=question, run_id=run_id,
        )
        result.draft = draft_result

        # ── Node 4: Synthesizer ───────────────────────────────────────────
        log.info("[%s] Running SynthesizerNode…", run_id)
        final_result = await self._synth.run(
            [draft_result], question=question, run_id=run_id,
        )
        result.report = final_result

        # ── Gate 2 ───────────────────────────────────────────────────────
        gate_2 = await self._plane.query_gate(run_id, GATE_2)
        result.gate_2 = gate_2
        log.info("[%s] Gate 2: %s — %s", run_id, gate_2.action.value, gate_2.reason)

        if gate_2.action == GateAction.TERMINATE:
            result.terminated_at = "gate_2"
        elif gate_2.action == GateAction.RECOVER:
            result.terminated_at = "gate_2_recover"
        # GateAction.PROCEED → result.terminated_at remains None → completed

        return self._finalise(result, t0)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _finalise(self, result: PipelineResult, t0: float) -> PipelineResult:
        """Attach run-level confidence statistics, timing, and token ledger."""
        result.elapsed_s    = time.perf_counter() - t0
        result.token_ledger = self._ledger

        state = self._plane._states.get(result.run_id)
        if state is None:
            return result

        result.cumulative_mean = state.cumulative_mean
        result.ci_95           = state.confidence_interval()

        result.trace = [
            NodeTrace(
                node_id=r.node_id,
                composite_mean=r.composite_mean,
                composite_variance=r.composite_variance,
                high_evaluator_variance=r.high_evaluator_variance,
                dimension_scores={
                    d.dimension: d.mean for d in r.dimension_scores
                },
            )
            for r in state.records
        ]
        return result


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------

def make_run1_pipeline(
    plane: ConfidencePlane,
    *,
    mock_mode: bool = True,
    planner_quality: str = "good",
) -> ResearchPipeline:
    """
    Run 1 baseline: PassThroughPolicy at both gates.
    The pipeline always proceeds regardless of confidence.
    """
    return ResearchPipeline(
        plane,
        gate_policy_1=PassThroughPolicy(),
        gate_policy_2=PassThroughPolicy(),
        mock_mode=mock_mode,
        planner_quality=planner_quality,
    )


def make_run2_pipeline(
    plane: ConfidencePlane,
    *,
    mock_mode: bool = True,
    planner_quality: str = "good",
    proceed_1: float = 0.75,
    recover_1: float = 0.50,
    proceed_2: float = 0.30,
    recover_2: float = 0.15,
) -> ResearchPipeline:
    """
    Run 2 gated: ThresholdGatePolicy at both gates.

    Gate 1 (after planner):
      ≥ proceed_1 → PROCEED
      ≥ recover_1 → RECOVER  (treated as TERMINATE in demo)
      <  recover_1 → TERMINATE
      high_evaluator_variance → TERMINATE regardless of composite mean

    Gate 2 (after synthesizer):
      cumulative_mean is the PRODUCT ∏cᵢ of all four node scores.
      With four nodes scoring ~0.80, ∏ ≈ 0.41, so thresholds are lower:
      ≥ proceed_2 (0.30) → PROCEED
      ≥ recover_2 (0.15) → RECOVER  (checkpoint to DrafterNode)
      <  recover_2       → TERMINATE
    """
    return ResearchPipeline(
        plane,
        gate_policy_1=ThresholdGatePolicy(
            proceed_threshold=proceed_1,
            recover_threshold=recover_1,
            checkpoint_node_id="planner",
        ),
        gate_policy_2=ThresholdGatePolicy(
            proceed_threshold=proceed_2,
            recover_threshold=recover_2,
            checkpoint_node_id="drafter",
        ),
        mock_mode=mock_mode,
        planner_quality=planner_quality,
    )
