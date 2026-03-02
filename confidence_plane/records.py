"""
confidence_plane/records.py
============================
All dataclasses for the Confidence Plane architecture.

Paper correspondence
--------------------
Section 2 — DimensionScore, ConfidenceRecord (the per-node confidence token)
Section 3.2 — compute_composite() formula
Section 3.3 — RunConfidenceState accumulated statistics (cumulative_mean,
               cumulative_variance, confidence_interval, adjust_for_correlation)

Design note: every formula below has a comment citing the paper section so that
a reader moving between the paper and this file can verify the 1:1 correspondence.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Evaluation methodology taxonomy
# ---------------------------------------------------------------------------

class EvalMethodology(Enum):
    """
    How a DimensionScore was produced.  The plane is methodology-agnostic —
    every evaluator emits the same DimensionScore structure regardless of how
    it was computed.  This field exists so that downstream tooling and humans
    can audit *why* a score was assigned.
    """
    DETERMINISTIC = "deterministic"  # schema checks, test runners, validators
    LLM_JUDGE     = "llm_judge"      # rubric-based multi-pass LLM evaluation
    EMBEDDING_SIM = "embedding_sim"  # cosine similarity for retrieval nodes
    CONSISTENCY   = "consistency"    # planning / reasoning consistency checks
    HUMAN_REVIEW  = "human_review"   # synchronous human evaluation


# ---------------------------------------------------------------------------
# Per-dimension score
# ---------------------------------------------------------------------------

@dataclass
class DimensionScore:
    """
    A single evaluated dimension of a node's output.

    Paper §2: "Each node emits a confidence token decomposed into dimension
    scores, one per evaluation criterion."

    source_reliability prior
    ------------------------
    Encodes epistemic trust in the *source* of the content being scored,
    independently of the evaluator's confidence in the score itself.

        1.0  — known corpus  (arXiv FAISS index; paper says "high reliability")
        0.7  — web search result (unverified external content)
        0.5  — completely unverified / unknown source

    Effect (paper §3.2, eq. 4):
        adjusted_variance = variance / source_reliability

    Lower reliability inflates variance, conservatively propagating higher
    uncertainty into cumulative run confidence even when the point estimate
    looks fine.  This models the intuition that a good-looking score on a
    bad source is less trustworthy than a good-looking score on a known source.

    Placing source_reliability on DimensionScore (not ConfidenceRecord) is a
    deliberate design decision: different dimensions of the *same* retrieval
    call may come from sources with different reliability characteristics.
    """
    dimension:          str
    mean:               float           # point estimate in [0.0, 1.0]
    variance:           float           # evaluator uncertainty; high = ambiguous
    weight:             float           # contribution to composite score
    methodology:        EvalMethodology
    source_reliability: float = 1.0


# ---------------------------------------------------------------------------
# Per-node confidence record
# ---------------------------------------------------------------------------

@dataclass
class ConfidenceRecord:
    """
    The confidence token emitted by a single node in the computation graph.

    Paper §2: "At each node n_i, the evaluator produces a ConfidenceRecord
    containing one DimensionScore per rubric criterion."

    Fields set by the node wrapper before emission:
        node_id, run_id, dimension_scores, methodology, rubric_version,
        eval_pass_count

    Fields computed by calling compute_composite():
        composite_mean, composite_variance, high_evaluator_variance
    """
    node_id:                str
    run_id:                 str
    timestamp:              float          = field(default_factory=time.time)
    dimension_scores:       list[DimensionScore] = field(default_factory=list)

    # Populated by compute_composite() — do not set manually
    composite_mean:         float          = 0.0
    composite_variance:     float          = 0.0
    high_evaluator_variance: bool          = False

    methodology:            EvalMethodology = EvalMethodology.LLM_JUDGE
    rubric_version:         Optional[str]  = None
    eval_pass_count:        int            = 1

    def compute_composite(self) -> None:
        """
        Compute composite_mean, composite_variance, and high_evaluator_variance
        from dimension_scores.

        Paper §3.2, equations 2–4:

          composite_mean = Σ(w_i · μ_i) / Σ(w_i)                           [eq. 2]

          adjusted_variance_i = σ_i² / source_reliability_i                  [eq. 4]

          composite_variance = Σ(w_i² · adjusted_variance_i) / (Σ w_i)²     [eq. 3]

        Equation 3 is the standard formula for the variance of a weighted mean
        under the assumption of independence across dimensions (first-order
        approximation, paper §3.2 footnote 2).

        high_evaluator_variance is set when any dimension's adjusted standard
        deviation exceeds 0.15 — i.e., when we are uncertain about the score
        itself.  A gate policy can use this as a "uncertainty about uncertainty"
        signal to route to TERMINATE regardless of the composite point estimate.
        """
        if not self.dimension_scores:
            # No evidence — leave defaults (0.0 / 0.0 / False)
            return

        total_weight = sum(d.weight for d in self.dimension_scores)
        if total_weight == 0.0:
            return

        # --- eq. 2: weighted mean -------------------------------------------
        self.composite_mean = (
            sum(d.mean * d.weight for d in self.dimension_scores) / total_weight
        )

        # --- eq. 4 → eq. 3: source-reliability-adjusted weighted variance ---
        # Guard against source_reliability == 0 (should never occur in practice
        # but a misconfigured node shouldn't crash the plane).
        def adjusted_var(d: DimensionScore) -> float:
            return d.variance / max(d.source_reliability, 1e-10)

        self.composite_variance = (
            sum(d.weight ** 2 * adjusted_var(d) for d in self.dimension_scores)
            / total_weight ** 2
        )

        # --- high-variance flag ---------------------------------------------
        # We flag on *adjusted* std so that low source_reliability inflates the
        # flag trigger, not just the variance number.
        self.high_evaluator_variance = any(
            math.sqrt(adjusted_var(d)) > 0.15
            for d in self.dimension_scores
        )


# ---------------------------------------------------------------------------
# Per-run accumulated confidence state
# ---------------------------------------------------------------------------

@dataclass
class RunConfidenceState:
    """
    Accumulates ConfidenceRecords for a single pipeline run and exposes
    the run-level statistics used by gate policies.

    Paper §3.3: "The Confidence Plane maintains RunConfidenceState for each
    active run, updating it as records arrive and exposing it synchronously
    to gate policies."

    All statistics are computed as read-only properties from self.records so
    that the state is always consistent — there is no separate "recompute"
    step that could be forgotten.

    The records list is in insertion order, which is also the topological
    order of the computation graph (nodes emit records as they complete,
    and a gate waits for all upstream records before evaluating).
    """
    run_id:  str
    records: list[ConfidenceRecord] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Paper §3.3, eq. 5:  C_chain = ∏ c_i
    # ------------------------------------------------------------------

    @property
    def cumulative_mean(self) -> float:
        """
        Product of composite means across all records in this run.

        Paper §3.3, eq. 5:  C_chain = ∏ c_i

        This models the intuition that uncertainties compound geometrically
        in a chain: five nodes each at 0.90 yield C_chain ≈ 0.59.
        Independence across nodes is assumed (first-order approximation).
        """
        if not self.records:
            return 1.0  # No uncertainty accumulated yet
        result = 1.0
        for r in self.records:
            result *= r.composite_mean
        return result

    # ------------------------------------------------------------------
    # Paper §3.3, eq. 6:  delta method for variance of a product
    # ------------------------------------------------------------------

    @property
    def cumulative_variance(self) -> float:
        """
        Variance of the cumulative confidence estimate, derived via the
        delta method for a product of random variables.

        Paper §3.3, eq. 6:
          Var(∏ X_i) ≈ (∏ μ_i)² · Σ_i (σ_i² / μ_i²)

        Derivation sketch (for readers verifying paper ↔ code):
          Let f(x_1, …, x_n) = ∏ x_i.
          ∂f/∂x_i = (∏ x_j) / x_i
          Delta method: Var(f) ≈ Σ_i (∂f/∂x_i)² · σ_i²
                                = (∏ μ_j)² · Σ_i σ_i²/μ_i²

        Edge case: if any μ_i = 0 the product is 0 and the relative variance
        is numerically undefined.  We return 0.0 — the gate will TERMINATE
        on a zero cumulative_mean anyway.
        """
        if not self.records:
            return 0.0

        mean_product = self.cumulative_mean
        if mean_product == 0.0:
            return 0.0

        # Guard against μ_i = 0 in the denominator (extreme edge case)
        sum_relative_variances = sum(
            r.composite_variance / max(r.composite_mean ** 2, 1e-10)
            for r in self.records
        )
        return mean_product ** 2 * sum_relative_variances

    @property
    def cumulative_std(self) -> float:
        return math.sqrt(self.cumulative_variance)

    # ------------------------------------------------------------------
    # Normal-approximation confidence interval
    # ------------------------------------------------------------------

    def confidence_interval(self, z: float = 1.96) -> tuple[float, float]:
        """
        Return a (lower, upper) confidence interval for the cumulative mean.

        Uses a normal approximation: CI = mean ± z · std

        Clamping to [0, 1]: cumulative_mean is a probability (product of
        scores in [0,1]), so any CI bound outside [0, 1] is artefactual
        noise from the normal approximation.  Clamping is conservative and
        correct — it never makes the interval appear wider than reality.

        z=1.96 gives a 95% CI by default (paper §3.3).
        """
        mean = self.cumulative_mean
        std  = self.cumulative_std
        return (
            max(0.0, mean - z * std),
            min(1.0, mean + z * std),
        )

    # ------------------------------------------------------------------
    # Paper §3.4, eq. 7:  first-order correlation correction
    # ------------------------------------------------------------------

    def adjust_for_correlation(
        self, correlation_matrix: list[list[float]]
    ) -> float:
        """
        First-order correction to cumulative_mean when records are not
        independent (e.g., they share an upstream retrieval node whose
        errors propagate to multiple downstream nodes).

        Paper §3.4, eq. 7:
          adjusted = C_chain − Σ_{i<j} ρ_{ij} · √(p_i(1−p_i) · p_j(1−p_j))

        Matrix convention: rows/columns index records in insertion order
        (same order as self.records).  The caller constructs the matrix;
        this method only reads it.

        Interpretation of the correction term:
          Each off-diagonal ρ_{ij} > 0 means nodes i and j tend to fail
          together.  The product √(p_i(1-p_i)·p_j(1-p_j)) is the geometric
          mean of the Bernoulli standard deviations — it scales the correction
          by how much either node's score could vary.  Positive correlation
          lowers the adjusted estimate; negative correlation raises it.
        """
        n = len(self.records)
        independent = self.cumulative_mean

        correction = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                p_i = self.records[i].composite_mean
                p_j = self.records[j].composite_mean
                rho = correlation_matrix[i][j]
                correction += rho * math.sqrt(
                    p_i * (1.0 - p_i) * p_j * (1.0 - p_j)
                )

        return independent - correction

    # ------------------------------------------------------------------
    # Diagnostic helpers
    # ------------------------------------------------------------------

    @property
    def high_variance_flags(self) -> list[str]:
        """
        node_ids of records where the evaluator flagged high variance.
        A non-empty list means we are uncertain *about* the confidence
        estimates themselves — the gate policy uses this to route to
        TERMINATE rather than RECOVER.
        """
        return [r.node_id for r in self.records if r.high_evaluator_variance]
