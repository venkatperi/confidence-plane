"""
demo/nodes/planner.py
=====================
PlannerNode — QueryInterpreter stage.

Takes a raw research question and produces a structured execution plan:
  • sub_questions   — decomposed answerable sub-questions
  • constraints     — identified scope constraints
  • assumptions     — explicit interpretive decisions (key for hard gate)
  • corpus_queries  — queries for the FAISS arXiv index
  • web_queries     — queries for web search (recency)

Confidence tracking
-------------------
Evaluated by: demo/rubrics/planning.md  (LLM_JUDGE, 3 passes)
Hard gate:    assumption_explicitness < 0.60 → high_evaluator_variance = True
Gate 1 fires at this node's output; the pipeline checks the gate before
handing the plan to the retrieval node.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

from confidence_plane import ConfidencePlane
from confidence_plane.adapters.semantic_kernel import confidence_tracked
from confidence_plane.evaluator import RubricEvaluator
from confidence_plane.token_ledger import TokenLedger

_DEMO_DIR = Path(__file__).parent.parent
_PLANNING_RUBRIC = _DEMO_DIR / "rubrics" / "planning.md"

# ---------------------------------------------------------------------------
# Canned mock outputs
# ---------------------------------------------------------------------------

# Good plan: all assumptions explicit, dual-source strategy, both parts covered.
_GOOD_PLAN: dict[str, Any] = {
    "sub_questions": [
        {
            "id": "SQ1",
            "text": "Formal mathematical definition of classical delta-method uncertainty propagation in sequential systems.",
            "source": "corpus",
            "rationale": "Foundational metrology literature; well-indexed in arXiv corpus.",
        },
        {
            "id": "SQ2",
            "text": "Theoretical models for uncertainty accumulation across steps in LLM agent pipelines.",
            "source": "corpus",
            "rationale": "Published theoretical NeurIPS/ICML work; strong corpus coverage.",
        },
        {
            "id": "SQ3",
            "text": "Structural differences between classical Gaussian propagation and compositional LLM uncertainty.",
            "source": "corpus",
            "rationale": "Comparative analysis; best sourced from survey papers in corpus.",
        },
        {
            "id": "SQ4",
            "text": "Runtime (inference-time) uncertainty intervention methods for LLM agents published in the last 12 months.",
            "source": "web",
            "rationale": "Recency constraint: web search reaches current arXiv listings beyond corpus snapshot.",
        },
    ],
    "constraints": [
        "Comparison is between LLM agent uncertainty and classical error propagation — not a standalone survey of either.",
        "Temporal scope: 'recent' is interpreted as the 12 months preceding retrieval date.",
        "Runtime intervention: during-inference only (not fine-tuning or training-time calibration).",
        "The question is compound: Part A (theoretical comparison) and Part B (runtime interventions) are co-equal goals.",
    ],
    "assumptions": [
        (
            "Classical error propagation = GUM/delta-method family (first-order Taylor expansion). "
            "Bayesian and Monte Carlo approaches are out of scope unless retrieval surfaces strong literature; "
            "this exclusion is recorded explicitly."
        ),
        (
            "'Recent' = 12 months prior to retrieval date (2024-01 to 2025-01). "
            "This temporal window is an explicit interpretive choice; a different window would change scope."
        ),
        (
            "Runtime intervention means applied during a single pipeline inference run — excludes "
            "weight updates, adapter fine-tuning, and post-hoc calibration."
        ),
        (
            "Both Part A (theoretical comparison) and Part B (runtime interventions) are required. "
            "A plan addressing only one part is incomplete."
        ),
    ],
    "corpus_queries": [
        "LLM uncertainty propagation multi-agent sequential reasoning",
        "Gaussian error propagation delta method compositional uncertainty",
        "confidence calibration LLM pipeline agent framework",
    ],
    "web_queries": [
        "LLM runtime uncertainty intervention 2024 arxiv preprint",
        "multi-step LLM uncertainty quantification empirical 2024",
    ],
}

# Bad plan: assumptions list empty → assumption_explicitness ≈ 0.0 → hard gate fires.
_BAD_PLAN: dict[str, Any] = {
    "sub_questions": [
        {
            "id": "SQ1",
            "text": "How do LLM agents handle uncertainty?",
            "source": "corpus",
            "rationale": None,
        },
        {
            "id": "SQ2",
            "text": "What intervention methods exist for improving LLM reliability?",
            "source": "corpus",
            "rationale": None,
        },
    ],
    "constraints": [
        "Focus on LLM-based agents.",
        "Recent literature.",
    ],
    # Empty assumptions list: forces assumption_explicitness < 0.60 → hard gate
    "assumptions": [],
    "corpus_queries": [
        "LLM uncertainty",
        "LLM reliability interventions",
    ],
    "web_queries": [],
}


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class PlannerNode:
    """
    QueryInterpreter / Planner node.

    Parameters
    ----------
    plane : ConfidencePlane
        The confidence plane to emit records to.
    mock_mode : bool
        Skip LLM calls and return a canned plan.
    mock_quality : "good" | "bad"
        Which canned plan to return in mock mode.
        "bad" produces an empty assumptions list, triggering the
        assumption_explicitness hard gate.
    mock_mean : float
        Centre of the evaluator mock-score distribution.
        Overridden to 0.40 when mock_quality="bad".
    mock_std : float
        Spread of the evaluator mock-score distribution.
    """

    NODE_ID = "planner"

    def __init__(
        self,
        plane: ConfidencePlane,
        *,
        mock_mode: bool = True,
        mock_quality: str = "good",
        mock_mean: float = 0.85,
        mock_std: float = 0.04,
        token_ledger: TokenLedger | None = None,
    ) -> None:
        self._plane = plane
        self._mock_mode = mock_mode
        self._mock_quality = mock_quality
        self._token_ledger = token_ledger

        # Bad-quality plans score low on assumption_explicitness;
        # force the mock evaluator centre below the 0.60 hard-gate threshold.
        eff_mean = mock_mean if mock_quality == "good" else 0.40

        self._evaluator = RubricEvaluator(
            rubric_path=_PLANNING_RUBRIC,
            node_id=self.NODE_ID,
            mock_mode=mock_mode,
            mock_mean=eff_mean,
            mock_std=mock_std,
            token_ledger=token_ledger,
        )

        # Bind confidence tracking at init time so self.run is the public API.
        self.run = confidence_tracked(
            self.NODE_ID,
            plane,
            self._evaluator.evaluate,
        )(self._do_run)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _do_run(self, question: str) -> dict[str, Any]:
        """Return a structured plan for the given research question."""
        if self._mock_mode:
            return _GOOD_PLAN if self._mock_quality == "good" else _BAD_PLAN
        # In real-LLM mode: "bad" quality injects the bad mock plan so that
        # the LLM evaluator sees a plan with empty assumptions and the hard
        # gate reliably fires — demonstrating Scenario B even in real mode.
        if self._mock_quality == "bad":
            return _BAD_PLAN
        return await self._llm_plan(question)

    async def _llm_plan(self, question: str) -> dict[str, Any]:
        import anthropic

        client = anthropic.AsyncAnthropic()
        system = textwrap.dedent("""\
            You are a research planning agent. Given a research question, produce a
            structured execution plan as a JSON object with exactly these top-level keys:

            {
              "sub_questions": [
                {"id": "SQ1", "text": "...", "source": "corpus|web", "rationale": "..."}
              ],
              "constraints": ["..."],
              "assumptions": ["..."],
              "corpus_queries": ["..."],
              "web_queries": ["..."]
            }

            Rules:
            - Decompose the question into 3–5 specific, independently answerable sub-questions.
            - Route each sub-question to "corpus" (FAISS arXiv index) or "web" (for recency <12 months).
            - List every explicit constraint in the question.
            - Record EVERY interpretive decision as an explicit assumption: temporal scope, what
              "classical" means, what "recent" means, what "runtime intervention" means, etc.
            - Provide 2–4 corpus_queries and 1–3 web_queries.
            - Return ONLY the JSON object, no other text.
        """)

        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": f"Research question: {question}"}],
        )
        if self._token_ledger is not None:
            self._token_ledger.record(
                node_id=self.NODE_ID,
                call_type="generate",
                model="claude-sonnet-4-6",
                usage=response.usage,
            )
        raw = response.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE)
        raw = raw.strip()
        # Extract JSON object if the model wrapped it in prose
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            raw = m.group(0)
        return json.loads(raw)
