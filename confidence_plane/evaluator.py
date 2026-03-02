"""
confidence_plane/evaluator.py
==============================
LLM-judge rubric evaluator with multi-pass consensus.

Used by demo nodes to produce ConfidenceRecords from structured rubrics.
This module is framework-agnostic — it uses the Anthropic client directly
and does not import from semantic_kernel.

Design overview
---------------
RubricEvaluator is constructed with a rubric file path (markdown).  Its
``evaluate(output, run_id) -> ConfidenceRecord`` method is the evaluator
callable expected by ``confidence_tracked()``.

Multi-pass consensus (Paper §5.2)
----------------------------------
The evaluator runs ``num_passes`` independent LLM judge calls in parallel.
Per-dimension mean and variance are computed across passes.  High inter-pass
variance (adjusted_std > 0.15) signals that the evaluator itself is uncertain
— ``high_evaluator_variance`` is set on the returned record.

Hard-gate enforcement
---------------------
Some rubric dimensions carry a hard gate: if the dimension mean falls below
a configured threshold the record is flagged regardless of inter-pass
variance.  The planning rubric's Assumption Explicitness dimension uses this:
a plan with few explicit assumptions is untrustworthy for downstream
execution even if all three judge passes agree.

Constructed via ``hard_gate_dims = {"assumption_explicitness": 0.60}``.

Mock mode
---------
Set MOCK_MODE=1 (env) or pass ``mock_mode=True`` to skip API calls.
Mock scores are drawn from Gaussian(mock_mean, mock_std), clamped to [0,1].
This makes the entire demo runnable without API keys.

Source reliability
------------------
All DimensionScores produced here carry source_reliability=0.90 — multi-pass
LLM judge consensus is treated as a high-reliability (but not perfect)
source.  This adjusts the variance contribution in compute_composite() as
``adjusted_variance = variance / 0.90``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import statistics
from pathlib import Path
from typing import Any

from .records import ConfidenceRecord, DimensionScore, EvalMethodology
from .token_ledger import TokenLedger

log = logging.getLogger(__name__)

_DEFAULT_MODEL = "claude-haiku-4-5-20251001"   # judge passes only need a fast, cheap model
_NUM_PASSES = 3
_SOURCE_RELIABILITY = 0.90   # multi-pass LLM judge consensus


# ---------------------------------------------------------------------------
# Rubric parsing
# ---------------------------------------------------------------------------

def _parse_rubric(rubric_path: Path) -> tuple[str, dict[str, float]]:
    """
    Parse a rubric markdown file and return the full text plus a
    mapping of snake_case dimension name → weight.

    Expects sections of the form::

        ## Dimension N: <Name>

        **Weight: X.XX**

    The dimension name is converted to snake_case (spaces → underscores,
    non-alphanumeric characters stripped).
    """
    text = rubric_path.read_text(encoding="utf-8")

    # Match each ## Dimension header plus the Weight line that follows it.
    # re.DOTALL lets .* cross newlines; ? makes it non-greedy so we stop at
    # the next Weight line rather than consuming the whole document.
    pattern = re.compile(
        r"##\s+Dimension\s+[\w-]+:\s+(.+?)\n.*?\*\*Weight:\s+([\d.]+)\*\*",
        re.DOTALL,
    )

    weights: dict[str, float] = {}
    for m in pattern.finditer(text):
        name_raw = m.group(1).strip()
        weight   = float(m.group(2))
        name_key = re.sub(r"[\s\-]+", "_", name_raw).lower()
        name_key = re.sub(r"[^a-z0-9_]", "", name_key)
        weights[name_key] = weight

    return text, weights


# ---------------------------------------------------------------------------
# Hard-gate parsing (optional)
# ---------------------------------------------------------------------------

def _parse_hard_gate(rubric_path: Path) -> dict[str, float]:
    """
    Scan the rubric for hard-gate declarations of the form::

        **Hard gate:** If <Dimension Name> scores below **X.XX**

    Returns a mapping: snake_case_dimension → threshold.
    Returns an empty dict when no hard gate is declared.
    """
    text = rubric_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"\*\*Hard gate:\*\*.*?If\s+(.+?)\s+scores below\s+\*\*([\d.]+)\*\*",
        re.IGNORECASE | re.DOTALL,
    )
    gates: dict[str, float] = {}
    for m in pattern.finditer(text):
        name_raw = m.group(1).strip()
        threshold = float(m.group(2))
        name_key = re.sub(r"[\s\-]+", "_", name_raw).lower()
        name_key = re.sub(r"[^a-z0-9_]", "", name_key)
        gates[name_key] = threshold
    return gates


# ---------------------------------------------------------------------------
# RubricEvaluator
# ---------------------------------------------------------------------------

class RubricEvaluator:
    """
    Evaluates node output against a markdown rubric using Claude as LLM judge.

    Runs ``num_passes`` independent scoring calls in parallel and computes
    per-dimension mean and variance across passes.  High inter-pass variance
    triggers the ``high_evaluator_variance`` flag on the returned
    ConfidenceRecord via the standard compute_composite() threshold (adjusted
    std > 0.15).

    Hard-gate enforcement runs *after* compute_composite(): if a flagged
    dimension's mean score falls below the configured threshold,
    ``high_evaluator_variance`` is forced to True regardless of inter-pass
    spread.  This allows rubric designers to declare "a plan with assumption
    explicitness < 0.60 is always untrustworthy for downstream execution."

    Parameters
    ----------
    rubric_path : str | Path
        Path to the rubric markdown file.
    node_id : str
        Node this evaluator is attached to.  Used only for logging —
        ``confidence_tracked`` stamps the authoritative node_id on the record.
    num_passes : int
        Number of independent judge passes.  Default 3.
    model : str
        Claude model to use.  Default claude-sonnet-4-6.
    mock_mode : bool | None
        If True, skip API calls and return synthetic scores.  If None,
        auto-detect from the MOCK_MODE environment variable.
    mock_mean : float
        Centre of mock score distribution.  Default 0.82.
    mock_std : float
        Spread of mock score distribution.  Default 0.05.
    hard_gate_dims : dict[str, float] | None
        Optional override for hard-gate thresholds.  If None, thresholds are
        parsed from the rubric file automatically.  Pass an empty dict ``{}``
        to disable hard gates regardless of what the rubric says.
    """

    def __init__(
        self,
        rubric_path: str | Path,
        node_id: str,
        *,
        num_passes: int = _NUM_PASSES,
        model: str = _DEFAULT_MODEL,
        mock_mode: bool | None = None,
        mock_mean: float = 0.82,
        mock_std: float = 0.05,
        hard_gate_dims: dict[str, float] | None = None,
        token_ledger: TokenLedger | None = None,
    ) -> None:
        self._rubric_path = Path(rubric_path)
        self._node_id     = node_id
        self._num_passes  = num_passes
        self._model       = model
        self._mock_mean   = mock_mean
        self._mock_std    = mock_std
        self._token_ledger = token_ledger

        # Auto-detect mock mode from env if not explicitly set
        if mock_mode is None:
            self._mock_mode = os.getenv("MOCK_MODE", "false").lower() in (
                "1", "true", "yes",
            )
        else:
            self._mock_mode = mock_mode

        self._rubric_text, self._weights = _parse_rubric(self._rubric_path)

        # Hard-gate thresholds: override → explicit param → parsed from rubric
        if hard_gate_dims is not None:
            self._hard_gates = hard_gate_dims
        else:
            self._hard_gates = _parse_hard_gate(self._rubric_path)

        log.debug(
            "RubricEvaluator(%s): rubric=%s dims=%s hard_gates=%s mock=%s",
            node_id,
            self._rubric_path.name,
            list(self._weights),
            self._hard_gates,
            self._mock_mode,
        )

    # ------------------------------------------------------------------
    # Public interface — signature matches confidence_tracked's evaluator
    # ------------------------------------------------------------------

    async def evaluate(self, output: Any, run_id: str) -> ConfidenceRecord:
        """
        Score node output against the rubric.

        Parameters
        ----------
        output : Any
            The node's output to evaluate.  Dicts/lists are JSON-serialised;
            strings are used as-is.
        run_id : str
            Current pipeline run identifier (used for logging).

        Returns
        -------
        ConfidenceRecord
            ``node_id`` and ``run_id`` are set to ``"__pending__"`` — the
            ``confidence_tracked`` decorator overwrites them authoritatively
            before submission to the plane.
        """
        output_str = (
            output
            if isinstance(output, str)
            else json.dumps(output, indent=2, default=str)
        )

        pass_scores = (
            self._mock_scores()
            if self._mock_mode
            else await self._judge_passes(output_str, run_id)
        )

        return self._build_record(pass_scores)

    # ------------------------------------------------------------------
    # Internal — LLM judge
    # ------------------------------------------------------------------

    async def _judge_passes(
        self,
        output_str: str,
        run_id: str,
    ) -> list[dict[str, float]]:
        """Run num_passes judge calls in parallel; return list of score dicts."""
        tasks = [
            self._single_pass(output_str, idx, run_id)
            for idx in range(self._num_passes)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        good: list[dict[str, float]] = []
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                log.warning(
                    "Judge pass %d/%d failed (node=%s run=%s): %s",
                    i + 1, self._num_passes, self._node_id, run_id, r,
                )
            else:
                good.append(r)

        if not good:
            raise RuntimeError(
                f"All {self._num_passes} judge passes failed "
                f"for node {self._node_id!r} run {run_id!r}"
            )
        return good

    async def _single_pass(
        self,
        output_str: str,
        pass_idx: int,
        run_id: str,
    ) -> dict[str, float]:
        """Call Claude once and return parsed dimension scores."""
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required for non-mock evaluation. "
                "Install with: pip install anthropic"
            ) from exc

        client = anthropic.AsyncAnthropic()

        system_prompt = (
            f"{self._rubric_text}\n\n"
            "You are the evaluator described above. "
            "Return ONLY the JSON object specified in the Output Format section. "
            "Do not include any other text, explanation, or markdown fencing."
        )
        user_message = (
            "Evaluate the following node output:\n\n"
            f"<output>\n{output_str}\n</output>"
        )

        log.debug(
            "Judge pass %d/%d  node=%s  run=%s",
            pass_idx + 1, self._num_passes, self._node_id, run_id,
        )

        response = await client.messages.create(
            model=self._model,
            max_tokens=512,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        if self._token_ledger is not None:
            self._token_ledger.record(
                node_id=self._node_id,
                call_type=f"eval_pass_{pass_idx + 1}",
                model=self._model,
                usage=response.usage,
            )

        raw = response.content[0].text.strip()
        return self._parse_scores(raw, pass_idx)

    def _parse_scores(self, raw: str, pass_idx: int) -> dict[str, float]:
        """Parse and validate the JSON score response from the LLM."""
        # Strip optional markdown code fences
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE,
        )
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Pass {pass_idx}: LLM returned invalid JSON: {raw!r}"
            ) from exc

        if "dimensions" not in data:
            raise ValueError(
                f"Pass {pass_idx}: JSON missing 'dimensions' key: {raw!r}"
            )

        scores: dict[str, float] = {}
        for dim, val in data["dimensions"].items():
            if not isinstance(val, (int, float)):
                raise ValueError(
                    f"Pass {pass_idx}: dimension {dim!r} value {val!r} is not numeric"
                )
            scores[dim] = max(0.0, min(1.0, float(val)))
        return scores

    # ------------------------------------------------------------------
    # Internal — mock mode
    # ------------------------------------------------------------------

    def _mock_scores(self) -> list[dict[str, float]]:
        """Return synthetic per-pass scores without calling the API."""
        import random

        passes: list[dict[str, float]] = []
        for _ in range(self._num_passes):
            pass_scores: dict[str, float] = {}
            for dim in self._weights:
                raw = random.gauss(self._mock_mean, self._mock_std)
                pass_scores[dim] = max(0.0, min(1.0, raw))
            passes.append(pass_scores)
        return passes

    # ------------------------------------------------------------------
    # Internal — record assembly
    # ------------------------------------------------------------------

    def _build_record(
        self,
        pass_scores: list[dict[str, float]],
    ) -> ConfidenceRecord:
        """
        Aggregate multi-pass scores into a ConfidenceRecord.

        For each dimension:
          mean   = arithmetic mean across passes
          var    = sample variance across passes (0.0 for single pass)

        DimensionScore weight is taken from the parsed rubric (fallback:
        equal weight across all dimensions).

        After compute_composite(), the hard-gate check runs: if any flagged
        dimension's mean is below its threshold, high_evaluator_variance is
        forced to True.
        """
        all_dims: set[str] = set()
        for ps in pass_scores:
            all_dims.update(ps.keys())

        n_dims = len(all_dims)
        dimension_scores: list[DimensionScore] = []

        for dim in sorted(all_dims):
            values = [ps[dim] for ps in pass_scores if dim in ps]
            dim_mean = statistics.mean(values)
            dim_var  = statistics.variance(values) if len(values) > 1 else 0.0
            weight   = self._weights.get(dim, 1.0 / n_dims if n_dims else 1.0)

            dimension_scores.append(
                DimensionScore(
                    dimension=dim,
                    mean=dim_mean,
                    variance=dim_var,
                    weight=weight,
                    methodology=EvalMethodology.LLM_JUDGE,
                    source_reliability=_SOURCE_RELIABILITY,
                )
            )

        record = ConfidenceRecord(
            node_id="__pending__",
            run_id="__pending__",
            methodology=EvalMethodology.LLM_JUDGE,
            dimension_scores=dimension_scores,
            eval_pass_count=len(pass_scores),
            rubric_version=self._rubric_path.stem,
        )
        record.compute_composite()

        # Hard-gate enforcement (Paper §5.2):
        # If a designated dimension's mean falls below its threshold,
        # the record is flagged regardless of inter-pass variance.
        # This allows downstream gate policies to reject low-quality
        # planning outputs even when the evaluator is in agreement.
        for dim, threshold in self._hard_gates.items():
            dim_score = next(
                (d for d in record.dimension_scores if d.dimension == dim), None,
            )
            if dim_score is not None and dim_score.mean < threshold:
                record.high_evaluator_variance = True
                log.info(
                    "Hard gate triggered: %s.%s=%.3f < %.2f (node=%s)",
                    self._rubric_path.stem,
                    dim,
                    dim_score.mean,
                    threshold,
                    self._node_id,
                )
                break  # one hard gate is enough to flag the record

        return record
