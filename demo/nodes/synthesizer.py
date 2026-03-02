"""
demo/nodes/synthesizer.py
=========================
SynthesizerNode — Final report synthesis stage.

Takes all drafted sections produced by DrafterNode and merges them into a
single coherent report that:
  • eliminates cross-section contradictions
  • aligns the conclusion to the original research question
  • represents recent literature proportionally

Confidence tracking
-------------------
Evaluated by: demo/rubrics/coherence.md  (LLM_JUDGE, 3 passes)
Gate 2 fires at this node's output.  The pipeline checks the gate after
the synthesis is produced; a low coherence score (RECOVER) checkpoints
back to the DrafterNode.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

from confidence_plane import ConfidencePlane
from confidence_plane.adapters.semantic_kernel import confidence_tracked
from confidence_plane.evaluator import RubricEvaluator
from confidence_plane.token_ledger import TokenLedger

_DEMO_DIR = Path(__file__).parent.parent
_COHERENCE_RUBRIC = _DEMO_DIR / "rubrics" / "coherence.md"

# ---------------------------------------------------------------------------
# Canned mock outputs
# ---------------------------------------------------------------------------

_MOCK_REPORT = """\
# Research Report: Uncertainty Propagation in LLM Agents vs. Classical Methods

## Executive Summary

This report addresses two co-equal questions: (A) how uncertainty propagation
in LLM-based agent pipelines compares theoretically to classical error
propagation methods, and (B) what runtime intervention approaches for LLM
uncertainty have been proposed in recent literature.

## Part A: Theoretical Comparison

Classical error propagation, as formalised in the GUM (ISO Guide to
Uncertainty in Measurement), treats uncertainty as a first-order Taylor
approximation — the delta method.  For a sequential pipeline, variances
add in quadrature, assuming independent, approximately linear stages.

LLM-based multi-agent pipelines diverge from this model in three key ways:

1. **Discreteness**: LLM outputs are sequences of discrete tokens, not
   continuous real-valued quantities.  There is no natural Jacobian to
   apply the delta method's partial-derivative formulation.

2. **Compositional accumulation**: Theoretical frameworks for LLM pipelines
   model per-step confidence as a scalar cᵢ ∈ [0, 1] and compute pipeline
   confidence as a product: C_chain = ∏ cᵢ.  Variance propagates via a
   delta-method analogue: Var(C_chain) ≈ (∏ μᵢ)² × Σ(σᵢ²/μᵢ²).  This
   is multiplicative rather than additive, causing faster degradation in
   long chains.

3. **Correlation structure**: Classical GUM assumes independent inputs;
   LLM agent steps share latent context (the conversation history and
   retrieved passages), making the independence assumption a first-order
   approximation that degrades with pipeline depth.

## Part B: Runtime Intervention Approaches (2024)

Recent literature (2024) has proposed several runtime intervention methods
that operate during inference, without model fine-tuning:

- **Confidence-gated pipelines**: Insert explicit confidence evaluation
  nodes between agent steps; gate the downstream computation on the
  cumulative confidence score falling above a threshold.  This prevents
  low-confidence intermediate results from propagating.

- **Rubric-based LLM judge scoring**: Use a separate LLM instance to
  score each node's output against a structured rubric before passing it
  downstream.  Multi-pass consensus reduces evaluator variance.

- **Conformal prediction wrappers**: Wrap LLM outputs in prediction sets
  with calibrated coverage guarantees, drawing on split-conformal
  calibration data to set coverage thresholds at runtime.

## Conclusions

Classical GUM error propagation and LLM pipeline uncertainty share a
mathematical ancestor (the delta method) but differ structurally: classical
methods operate on continuous differentiable functions with known Jacobians,
while LLM methods operate on discrete token distributions requiring empirical
calibration.  Recent runtime intervention proposals — confidence gating,
LLM-judge scoring, and conformal wrappers — address this gap without
requiring model retraining, providing a practical path to principled
uncertainty accounting in production multi-agent systems.

The theoretical literature is well-established for single-model settings
(2022–2023); multi-agent pipeline uncertainty is an active open problem
with the most relevant empirical results appearing in 2024 preprints.
"""

_MOCK_REPORT_BAD = """\
# Report

## Summary

LLMs have uncertainty. Classical methods also have uncertainty. They are
different. Some papers discuss this. Future work should investigate.

This report combines the sections that were drafted earlier.
"""


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class SynthesizerNode:
    """
    Final report synthesis node.

    Parameters
    ----------
    plane : ConfidencePlane
    mock_mode : bool
        Skip LLM calls and return a canned report.
    mock_quality : "good" | "bad"
        "bad" returns a poorly coherent report that scores low on
        cross-section consistency and original question alignment.
    mock_mean : float
        Centre of the evaluator mock-score distribution.
    mock_std : float
        Spread of the evaluator mock-score distribution.
    """

    NODE_ID = "synthesizer"

    def __init__(
        self,
        plane: ConfidencePlane,
        *,
        mock_mode: bool = True,
        mock_quality: str = "good",
        mock_mean: float = 0.83,
        mock_std: float = 0.05,
        token_ledger: TokenLedger | None = None,
    ) -> None:
        self._plane = plane
        self._mock_mode = mock_mode
        self._mock_quality = mock_quality
        self._token_ledger = token_ledger

        eff_mean = mock_mean if mock_quality == "good" else 0.45

        self._evaluator = RubricEvaluator(
            rubric_path=_COHERENCE_RUBRIC,
            node_id=self.NODE_ID,
            mock_mode=mock_mode,
            mock_mean=eff_mean,
            mock_std=mock_std,
            hard_gate_dims={},  # no hard gate on coherence
            token_ledger=token_ledger,
        )

        self.run = confidence_tracked(
            self.NODE_ID,
            plane,
            self._evaluator.evaluate,
        )(self._do_run)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _do_run(
        self,
        sections: list[dict[str, Any]],
        question: str = "",
    ) -> dict[str, Any]:
        """
        Synthesise multiple draft sections into a single coherent report.

        Returns a dict so the coherence evaluator can compare sections
        against the final report and against the original question.
        """
        if self._mock_mode:
            report = _MOCK_REPORT if self._mock_quality == "good" else _MOCK_REPORT_BAD
            return {
                "report":          report,
                "question":        question,
                "input_sections":  [s.get("draft", "") for s in sections],
            }
        return await self._llm_synthesise(sections, question)

    async def _llm_synthesise(
        self,
        sections: list[dict[str, Any]],
        question: str,
    ) -> dict[str, Any]:
        import anthropic

        client = anthropic.AsyncAnthropic()
        section_block = "\n\n---\n\n".join(
            f"Section {i+1}:\n{s.get('draft', '')}"
            for i, s in enumerate(sections)
        )

        system = textwrap.dedent("""\
            You are a research synthesis editor. You will receive multiple independently
            drafted sections and must merge them into a single, coherent final report.

            Rules:
            - Resolve any terminological inconsistencies across sections.
            - Eliminate direct contradictions; where sections disagree, explicitly
              note the tension and provide a reconciled position.
            - Ensure the conclusion directly addresses the original research question
              including all its sub-parts.
            - Represent recent literature (last 12 months) proportionally.
            - Aim for 600–800 words.  Use markdown headers.
        """)

        user = (
            f"Original research question:\n{question}\n\n"
            f"Sections to synthesise:\n\n{section_block}"
        )

        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if self._token_ledger is not None:
            self._token_ledger.record(
                node_id=self.NODE_ID,
                call_type="generate",
                model="claude-sonnet-4-6",
                usage=response.usage,
            )
        report = response.content[0].text.strip()

        return {
            "report":         report,
            "question":       question,
            "input_sections": [s.get("draft", "") for s in sections],
        }
