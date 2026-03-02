"""
demo/nodes/drafter.py
=====================
DrafterNode — Content drafting stage.

Takes the retrieval result produced by RetrievalNode and produces a prose
section that integrates the retrieved passages into a coherent answer to the
research question.

The draft is grounded in the retrieved content.  The evaluator checks factual
accuracy (every claim traceable to a passage), coverage (all major retrieved
findings used), and source fidelity (attributions match passages).

Confidence tracking
-------------------
Evaluated by: demo/rubrics/content_quality.md  (LLM_JUDGE, 3 passes)
No hard gate on this node.
source_reliability on dimension scores reflects the retrieval source:
  1.0 for corpus passages, 0.7 for web passages.
In mock mode all dimensions use 0.9 (multi-pass consensus).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from confidence_plane import ConfidencePlane
from confidence_plane.adapters.semantic_kernel import confidence_tracked
from confidence_plane.evaluator import RubricEvaluator
from confidence_plane.token_ledger import TokenLedger

_DEMO_DIR = Path(__file__).parent.parent
_CONTENT_QUALITY_RUBRIC = _DEMO_DIR / "rubrics" / "content_quality.md"

# ---------------------------------------------------------------------------
# Canned mock draft (grounded in example corpus passages)
# ---------------------------------------------------------------------------

_MOCK_DRAFT = """\
## Theoretical Comparison: LLM Agent Uncertainty vs. Classical Error Propagation

Classical error propagation, as formalised in the GUM (ISO Guide to the
Expression of Uncertainty in Measurement), treats uncertainty as a
first-order Taylor approximation of the output function with respect to
its inputs.  For a function f(x₁, …, xₙ) over independent inputs, the
combined standard uncertainty is:

    u²(y) = Σ (∂f/∂xᵢ)² u²(xᵢ)

This delta-method formulation assumes linearity (or near-linearity) in the
region of interest, Gaussian input distributions, and independence across
input uncertainties.  It produces a closed-form propagated variance that
is tractable to compute and easy to interpret.

LLM-based agent pipelines present a structurally different uncertainty
landscape.  Recent theoretical work has modelled per-step confidence as a
scalar in [0, 1] (a "confidence token") rather than a variance in
measurement units, reflecting the discrete nature of token distributions
and the absence of a natural metric space for LLM outputs.  The
compositional uncertainty across a k-step chain has been formalised as:

    C_chain = ∏ cᵢ   (product of per-step confidence estimates)

with variance propagated via the delta method:

    Var(C_chain) ≈ (∏ μᵢ)² × Σ (σᵢ²/μᵢ²)

This product formulation means that uncertainty accumulates
multiplicatively rather than additively, diverging from the classical
GUM model in two respects: (1) the independence assumption is explicitly
flagged as a first-order approximation that breaks down when agent steps
operate on shared latent state, and (2) the absence of a physical unit
for confidence makes the "derivative" in the Taylor expansion ill-defined.

A key structural difference is that classical GUM propagation operates on
continuous, differentiable functions with known Jacobians, while LLM
pipelines operate on discrete token sequences where the local Jacobian is
not available.  This motivates the use of empirical calibration and rubric-
based evaluation rather than analytic first-order derivatives.

### Sources

Retrieved from arXiv corpus:
- "Uncertainty Propagation in LLM Agent Pipelines" — theoretical framework
  for compositional uncertainty; product formula and delta-method variance.
- "Calibrated Confidence for LLM-Based Decision Systems" — runtime scoring
  approach; empirical calibration methodology.
- "On the Delta Method for Neural Network Uncertainty" — conditions under
  which the delta method provides valid bounds for deep learning outputs.
"""

_MOCK_DRAFT_BAD = """\
## Some Thoughts on LLM Uncertainty

Language models are uncertain sometimes. Classical methods use error bars.
LLMs are different because they use tokens. There are probably some papers
about this. Recent work in 2024 has shown things.

Uncertainty is important for AI systems to handle correctly.
"""


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class DrafterNode:
    """
    Content drafting node.

    Parameters
    ----------
    plane : ConfidencePlane
    mock_mode : bool
        Skip LLM calls and return a canned draft.
    mock_quality : "good" | "bad"
        Which canned draft to return.  "bad" returns a poorly grounded
        draft that scores low on factual accuracy and coverage.
    mock_mean : float
        Centre of the evaluator mock-score distribution.
    mock_std : float
        Spread of the evaluator mock-score distribution.
    """

    NODE_ID = "drafter"

    def __init__(
        self,
        plane: ConfidencePlane,
        *,
        mock_mode: bool = True,
        mock_quality: str = "good",
        mock_mean: float = 0.82,
        mock_std: float = 0.05,
        token_ledger: TokenLedger | None = None,
    ) -> None:
        self._plane = plane
        self._mock_mode = mock_mode
        self._mock_quality = mock_quality
        self._token_ledger = token_ledger

        eff_mean = mock_mean if mock_quality == "good" else 0.45

        self._evaluator = RubricEvaluator(
            rubric_path=_CONTENT_QUALITY_RUBRIC,
            node_id=self.NODE_ID,
            mock_mode=mock_mode,
            mock_mean=eff_mean,
            mock_std=mock_std,
            hard_gate_dims={},  # no hard gate on content quality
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
        retrieval_result: dict[str, Any],
        question: str = "",
    ) -> dict[str, Any]:
        """
        Draft a prose section grounded in retrieved passages.

        Returns a dict so the evaluator receives both the draft text and
        the passages it was grounded in — allowing the LLM judge to check
        factual accuracy and source fidelity.
        """
        if self._mock_mode:
            draft = _MOCK_DRAFT if self._mock_quality == "good" else _MOCK_DRAFT_BAD
            return {
                "draft":    draft,
                "question": question,
                "passages": retrieval_result.get("passages", []),
            }
        return await self._llm_draft(retrieval_result, question)

    async def _llm_draft(
        self,
        retrieval_result: dict[str, Any],
        question: str,
    ) -> dict[str, Any]:
        import anthropic
        import textwrap

        client   = anthropic.AsyncAnthropic()
        passages = retrieval_result.get("passages", [])
        passage_block = "\n\n".join(
            f"[{i+1}] {p['title']}\n{p['abstract']}"
            for i, p in enumerate(passages)
        )

        system = textwrap.dedent("""\
            You are a research drafter. You will receive a list of retrieved passages
            and a research question. Write a coherent prose section (400–600 words) that
            addresses the question using ONLY the content from the provided passages.

            Rules:
            - Every factual claim must be traceable to a specific passage.
            - Attribute claims using [N] inline citation markers matching the passage numbers.
            - Do not introduce facts beyond what the passages contain.
            - Cover all major findings that the passages collectively discuss.
        """)

        user = (
            f"Research question: {question}\n\n"
            f"Retrieved passages:\n\n{passage_block}\n\n"
            "Write the draft section now."
        )

        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1536,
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
        draft = response.content[0].text.strip()

        return {
            "draft":    draft,
            "question": question,
            "passages": passages,
        }
