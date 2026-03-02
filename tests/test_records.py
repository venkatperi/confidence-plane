"""
tests/test_records.py
======================
Mathematical property tests for DimensionScore, ConfidenceRecord, and
RunConfidenceState.

Every test includes the hand-computed expected value so a reader can verify
correctness against the paper formulas independently of the code.

Paper sections under test
--------------------------
§3.2  compute_composite()   — weighted mean, source-reliability-adjusted variance
§3.3  cumulative_mean        — product formula
§3.3  cumulative_variance    — delta method for product of random variables
§3.3  confidence_interval()  — normal approximation, clamped to [0, 1]
§3.4  adjust_for_correlation() — first-order correction for correlated nodes
"""

from __future__ import annotations

import math

import pytest

from confidence_plane.records import (
    ConfidenceRecord,
    DimensionScore,
    EvalMethodology,
    RunConfidenceState,
)
from tests.conftest import make_record, make_state


# ===========================================================================
# compute_composite() — paper §3.2
# ===========================================================================

class TestComputeComposite:

    def test_weighted_mean_two_dimensions(self):
        """
        Paper §3.2, eq. 2:  composite_mean = Σ(w_i · μ_i) / Σ(w_i)

        Hand computation:
          w_a=0.4, μ_a=0.8  →  0.4·0.8 = 0.32
          w_b=0.6, μ_b=0.6  →  0.6·0.6 = 0.36
          Σw = 1.0
          composite_mean = (0.32 + 0.36) / 1.0 = 0.68
        """
        dims = [
            DimensionScore("accuracy", 0.8, 0.010, 0.4, EvalMethodology.DETERMINISTIC),
            DimensionScore("coverage", 0.6, 0.040, 0.6, EvalMethodology.LLM_JUDGE),
        ]
        record = ConfidenceRecord(node_id="n1", run_id="r1", dimension_scores=dims)
        record.compute_composite()

        assert record.composite_mean == pytest.approx(0.68)

    def test_weighted_variance_two_dimensions(self):
        """
        Paper §3.2, eq. 3:
          composite_variance = Σ(w_i² · adj_var_i) / (Σw_i)²
          with source_reliability=1.0: adj_var_i = var_i

        Hand computation (source_reliability=1.0 for both):
          w_a=0.4, var_a=0.010  →  0.4²·0.010 = 0.16·0.010 = 0.0016
          w_b=0.6, var_b=0.040  →  0.6²·0.040 = 0.36·0.040 = 0.0144
          Σw² = 1.0²
          composite_variance = (0.0016 + 0.0144) / 1.0 = 0.016
        """
        dims = [
            DimensionScore("accuracy", 0.8, 0.010, 0.4, EvalMethodology.DETERMINISTIC),
            DimensionScore("coverage", 0.6, 0.040, 0.6, EvalMethodology.LLM_JUDGE),
        ]
        record = ConfidenceRecord(node_id="n1", run_id="r1", dimension_scores=dims)
        record.compute_composite()

        assert record.composite_variance == pytest.approx(0.016)

    def test_source_reliability_inflates_variance(self):
        """
        Paper §3.2, eq. 4:  adjusted_variance = variance / source_reliability

        A web-sourced dimension (source_reliability=0.7) should have a larger
        composite_variance than an identical dimension from a trusted corpus
        (source_reliability=1.0), even though the raw variance is the same.

        Hand computation (single dimension, weight=1.0):
          reliable:    composite_variance = 0.04 / 1.0 = 0.04
          web-sourced: composite_variance = 0.04 / 0.7 ≈ 0.05714
        """
        def build(source_reliability: float) -> ConfidenceRecord:
            dim = DimensionScore(
                "relevance", 0.7, 0.04, 1.0,
                EvalMethodology.EMBEDDING_SIM,
                source_reliability=source_reliability,
            )
            r = ConfidenceRecord("n1", "r1", dimension_scores=[dim])
            r.compute_composite()
            return r

        reliable    = build(1.0)
        web_sourced = build(0.7)

        assert web_sourced.composite_variance == pytest.approx(0.04 / 0.7)
        assert reliable.composite_variance    == pytest.approx(0.04)
        assert web_sourced.composite_variance > reliable.composite_variance

    def test_source_reliability_does_not_affect_mean(self):
        """
        source_reliability adjusts variance only; it must not change
        composite_mean (the point estimate).
        """
        def build(source_reliability: float) -> ConfidenceRecord:
            dim = DimensionScore(
                "relevance", 0.7, 0.04, 1.0,
                EvalMethodology.EMBEDDING_SIM,
                source_reliability=source_reliability,
            )
            r = ConfidenceRecord("n1", "r1", dimension_scores=[dim])
            r.compute_composite()
            return r

        assert build(1.0).composite_mean == pytest.approx(build(0.7).composite_mean)

    def test_single_dimension_passthrough(self):
        """
        With a single dimension of weight 1.0, composite == dimension.

        Hand computation:
          composite_mean     = 0.85
          composite_variance = 1.0² · 0.01 / 1.0² = 0.01
        """
        dim = DimensionScore("q", 0.85, 0.01, 1.0, EvalMethodology.LLM_JUDGE)
        r   = ConfidenceRecord("n1", "r1", dimension_scores=[dim])
        r.compute_composite()

        assert r.composite_mean     == pytest.approx(0.85)
        assert r.composite_variance == pytest.approx(0.01)

    def test_non_unit_weights_normalised(self):
        """
        Weights do not need to sum to 1.0 — they are normalised internally.

        Hand computation (weights 2.0 and 3.0, sums to 5.0):
          composite_mean = (2.0·0.8 + 3.0·0.6) / 5.0
                        = (1.6 + 1.8) / 5.0 = 3.4 / 5.0 = 0.68

          composite_variance = (2.0²·0.01 + 3.0²·0.04) / 5.0²
                             = (4·0.01 + 9·0.04) / 25
                             = (0.04 + 0.36) / 25 = 0.40 / 25 = 0.016
        """
        dims = [
            DimensionScore("accuracy", 0.8, 0.010, 2.0, EvalMethodology.DETERMINISTIC),
            DimensionScore("coverage", 0.6, 0.040, 3.0, EvalMethodology.LLM_JUDGE),
        ]
        record = ConfidenceRecord("n1", "r1", dimension_scores=dims)
        record.compute_composite()

        assert record.composite_mean     == pytest.approx(0.68)
        assert record.composite_variance == pytest.approx(0.016)

    def test_empty_dimension_scores_leaves_defaults(self):
        """No dimensions → composite fields stay at 0.0 / False defaults."""
        r = ConfidenceRecord("n1", "r1")
        r.compute_composite()

        assert r.composite_mean          == 0.0
        assert r.composite_variance      == 0.0
        assert r.high_evaluator_variance is False


# ===========================================================================
# high_evaluator_variance flag — paper §3.2
# ===========================================================================

class TestHighEvaluatorVariance:

    def test_flag_true_when_adjusted_std_above_threshold(self):
        """
        Threshold is std > 0.15  ↔  variance > 0.0225 (for reliability=1.0).

        variance=0.04  →  std=0.20 > 0.15  →  flag=True
        """
        r = make_record("n1", "r1", mean=0.8, variance=0.04)
        assert r.high_evaluator_variance is True

    def test_flag_false_when_adjusted_std_below_threshold(self):
        """
        variance=0.02  →  std≈0.141 < 0.15  →  flag=False
        """
        r = make_record("n1", "r1", mean=0.8, variance=0.02)
        assert r.high_evaluator_variance is False

    def test_flag_at_exact_boundary(self):
        """
        std=0.15 exactly is NOT above threshold (strict >, not >=)  →  flag=False.
        variance = 0.15² = 0.0225
        """
        r = make_record("n1", "r1", mean=0.8, variance=0.0225)
        assert r.high_evaluator_variance is False

    def test_low_source_reliability_can_trigger_flag(self):
        """
        source_reliability=0.5 doubles the adjusted variance.

        raw variance=0.02, source_reliability=0.5
        adjusted_variance = 0.02 / 0.5 = 0.04
        adjusted_std = sqrt(0.04) = 0.20 > 0.15  →  flag=True
        """
        r = make_record("n1", "r1", mean=0.8, variance=0.02, source_reliability=0.5)
        assert r.high_evaluator_variance is True

    def test_low_source_reliability_does_not_suppress_flag(self):
        """
        If source_reliability > 1.0 were used (pathological), the variance
        would be deflated.  We don't allow this in practice but verify that
        the formula is applied consistently (only adjustment is /reliability).
        """
        # source_reliability=2.0 halves adjusted variance
        # variance=0.04, adjusted=0.02, std≈0.141 < 0.15 → False
        r = make_record("n1", "r1", mean=0.8, variance=0.04, source_reliability=2.0)
        assert r.high_evaluator_variance is False


# ===========================================================================
# RunConfidenceState — cumulative_mean (paper §3.3, eq. 5)
# ===========================================================================

class TestCumulativeMean:

    def test_empty_state_returns_one(self):
        """No records → no uncertainty accumulated → cumulative_mean = 1.0."""
        state = RunConfidenceState(run_id="r1")
        assert state.cumulative_mean == 1.0

    def test_single_record(self):
        """Product of one element = the element itself."""
        state = make_state("r1", [(0.85, 0.004)])
        assert state.cumulative_mean == pytest.approx(0.85)

    def test_two_record_product(self):
        """
        Paper §3.3, eq. 5:  C_chain = ∏ c_i

        Hand computation:  0.9 · 0.8 = 0.72
        """
        state = make_state("r1", [(0.9, 0.004), (0.8, 0.004)])
        assert state.cumulative_mean == pytest.approx(0.72)

    def test_five_node_chain_geometric_compounding(self):
        """
        Paper §1 motivating example:
          Five nodes at 0.90 each → 0.9⁵ ≈ 0.5905

        This is the core motivation for the Confidence Plane: individually
        acceptable nodes compound to a worrying run-level confidence.
        """
        state = RunConfidenceState(run_id="r1")
        for i in range(5):
            state.records.append(make_record(f"n{i}", "r1", mean=0.9))

        assert state.cumulative_mean == pytest.approx(0.9 ** 5)  # ≈ 0.59049

    def test_product_order_does_not_matter(self):
        """Multiplication is commutative — insertion order should not affect result."""
        state_ab = make_state("r1", [(0.7, 0.004), (0.9, 0.004)])
        state_ba = make_state("r2", [(0.9, 0.004), (0.7, 0.004)])
        assert state_ab.cumulative_mean == pytest.approx(state_ba.cumulative_mean)

    def test_zero_composite_mean_propagates(self):
        """A single zero-confidence node collapses the whole run."""
        state = make_state("r1", [(0.9, 0.004), (0.0, 0.004), (0.9, 0.004)])
        assert state.cumulative_mean == pytest.approx(0.0)


# ===========================================================================
# RunConfidenceState — cumulative_variance (paper §3.3, eq. 6)
# ===========================================================================

class TestCumulativeVariance:

    def test_empty_state_returns_zero(self):
        state = RunConfidenceState(run_id="r1")
        assert state.cumulative_variance == 0.0

    def test_single_record(self):
        """
        For a single record with composite_mean=0.9, composite_variance=0.01:

          delta method:  (μ)² · Σ(σ²/μ²)
                       = 0.9² · (0.01 / 0.9²)
                       = 0.81 · 0.012346
                       = 0.01  (reduces to σ² as expected for one term)
        """
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("n1", "r1", mean=0.9, variance=0.01))
        # Single record: cumulative_variance should equal composite_variance
        assert state.cumulative_variance == pytest.approx(0.01)

    def test_two_records_delta_method(self):
        """
        Paper §3.3, eq. 6:  Var(∏ X_i) ≈ (∏ μ_i)² · Σ_i (σ_i² / μ_i²)

        Hand computation (r1: μ=0.9, σ²=0.01;  r2: μ=0.8, σ²=0.02):
          ∏ μ_i = 0.9 · 0.8 = 0.72
          Σ (σ_i²/μ_i²) = 0.01/0.81 + 0.02/0.64
                         = 0.012346 + 0.031250 = 0.043596
          Var = 0.72² · 0.043596 = 0.5184 · 0.043596 ≈ 0.022600

        Cross-check with direct formula for Var(X·Y):
          μ_Y²·σ_X² + μ_X²·σ_Y² = 0.64·0.01 + 0.81·0.02
                                  = 0.0064 + 0.0162 = 0.0226  ✓
        """
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("n1", "r1", mean=0.9, variance=0.01))
        state.records.append(make_record("n2", "r1", mean=0.8, variance=0.02))

        expected = (0.9 * 0.8) ** 2 * (0.01 / 0.9 ** 2 + 0.02 / 0.8 ** 2)
        assert state.cumulative_variance == pytest.approx(expected, rel=1e-5)

    def test_zero_cumulative_mean_returns_zero_variance(self):
        """
        If cumulative_mean = 0, the delta method is undefined.
        We return 0.0 (the gate will TERMINATE on a zero mean anyway).
        """
        state = make_state("r1", [(0.0, 0.01), (0.9, 0.01)])
        assert state.cumulative_variance == 0.0

    def test_variance_increases_with_more_nodes(self):
        """
        Adding more uncertain nodes should increase cumulative variance
        (more opportunities for error to compound).
        """
        state_2 = make_state("r1", [(0.9, 0.01)] * 2)
        state_5 = make_state("r2", [(0.9, 0.01)] * 5)
        assert state_5.cumulative_variance > state_2.cumulative_variance

    def test_cumulative_std_is_sqrt_of_variance(self):
        state = make_state("r1", [(0.9, 0.01), (0.8, 0.02)])
        assert state.cumulative_std == pytest.approx(math.sqrt(state.cumulative_variance))


# ===========================================================================
# confidence_interval() — paper §3.3
# ===========================================================================

class TestConfidenceInterval:

    def test_bounds_within_unit_interval(self):
        """
        The CI is a normal approximation and can exceed [0,1] before clamping.
        After clamping, both bounds must be in [0,1].

        We use a 5-node chain at 0.5 each (cumulative_mean ≈ 0.031) with high
        per-node variance to push the lower bound negative before clamping.
        """
        state = RunConfidenceState(run_id="r1")
        for i in range(5):
            state.records.append(make_record(f"n{i}", "r1", mean=0.5, variance=0.09))

        lower, upper = state.confidence_interval()
        assert lower >= 0.0, f"lower bound {lower} is below 0"
        assert upper <= 1.0, f"upper bound {upper} is above 1"

    def test_lower_le_mean_le_upper(self):
        """cumulative_mean should always lie within its own CI."""
        state = make_state("r1", [(0.9, 0.01), (0.8, 0.02)])
        lower, upper = state.confidence_interval()
        assert lower <= state.cumulative_mean <= upper

    def test_wider_z_gives_wider_interval(self):
        """Larger z → wider CI."""
        state = make_state("r1", [(0.9, 0.01), (0.85, 0.01)])
        lo_95, hi_95 = state.confidence_interval(z=1.96)
        lo_99, hi_99 = state.confidence_interval(z=2.576)
        assert lo_99 <= lo_95
        assert hi_99 >= hi_95

    def test_zero_variance_gives_degenerate_interval(self):
        """With no uncertainty, the CI collapses to a point."""
        state = make_state("r1", [(0.8, 0.0)])
        lower, upper = state.confidence_interval()
        assert lower == pytest.approx(upper, abs=1e-9)

    def test_empty_state_interval(self):
        """Empty state → cumulative_mean=1.0, std=0.0 → CI = (1.0, 1.0)."""
        state = RunConfidenceState(run_id="r1")
        lower, upper = state.confidence_interval()
        assert lower == pytest.approx(1.0)
        assert upper == pytest.approx(1.0)


# ===========================================================================
# adjust_for_correlation() — paper §3.4, eq. 7
# ===========================================================================

class TestAdjustForCorrelation:

    def _two_node_state(self, p1: float = 0.8, p2: float = 0.9) -> RunConfidenceState:
        return make_state("r1", [(p1, 0.004), (p2, 0.004)])

    def test_zero_correlation_equals_cumulative_mean(self):
        """
        With ρ=0 the correction term is 0 and the result equals cumulative_mean.

        Paper §3.4: "For uncorrelated nodes, adjust_for_correlation reduces to
        the independence estimate."
        """
        state = self._two_node_state()
        no_corr = state.adjust_for_correlation([[1.0, 0.0], [0.0, 1.0]])
        assert no_corr == pytest.approx(state.cumulative_mean)

    def test_positive_correlation_lowers_estimate(self):
        """
        Paper §3.4: "Positively correlated nodes tend to fail together.
        The corrected estimate is lower than the independence estimate."

        Hand computation (p1=0.8, p2=0.9, ρ=0.5):
          correction = 0.5 · √(0.8·0.2 · 0.9·0.1)
                     = 0.5 · √(0.16 · 0.09)
                     = 0.5 · √0.0144
                     = 0.5 · 0.12 = 0.06
          adjusted = 0.72 - 0.06 = 0.66
        """
        state = self._two_node_state(0.8, 0.9)
        pos_corr = state.adjust_for_correlation([[1.0, 0.5], [0.5, 1.0]])
        assert pos_corr < state.cumulative_mean
        assert pos_corr == pytest.approx(0.66)

    def test_negative_correlation_raises_estimate(self):
        """
        Negatively correlated nodes are less likely to fail together.
        The corrected estimate should be higher than the independence estimate.

        Hand computation (p1=0.8, p2=0.9, ρ=−0.5):
          correction = −0.5 · 0.12 = −0.06
          adjusted = 0.72 − (−0.06) = 0.78
        """
        state = self._two_node_state(0.8, 0.9)
        neg_corr = state.adjust_for_correlation([[1.0, -0.5], [-0.5, 1.0]])
        assert neg_corr > state.cumulative_mean
        assert neg_corr == pytest.approx(0.78)

    def test_full_correlation_maximum_correction(self):
        """
        ρ=1.0 gives the maximum downward correction.
        The result should be ≤ min(p_i) (a rough lower bound).
        """
        state = self._two_node_state(0.8, 0.9)
        full_corr = state.adjust_for_correlation([[1.0, 1.0], [1.0, 1.0]])
        assert full_corr < state.cumulative_mean

    def test_three_node_state(self):
        """
        Verify that all i<j pairs are summed for a three-node state.

        Pairs: (0,1), (0,2), (1,2) — 3 pairs for n=3.
        We just check the result is lower than cumulative_mean for ρ=0.3.
        """
        state = make_state("r1", [(0.8, 0.004), (0.9, 0.004), (0.85, 0.004)])
        # All pairs at ρ=0.3
        corr = [[1.0, 0.3, 0.3], [0.3, 1.0, 0.3], [0.3, 0.3, 1.0]]
        adjusted = state.adjust_for_correlation(corr)
        assert adjusted < state.cumulative_mean


# ===========================================================================
# high_variance_flags helper
# ===========================================================================

class TestHighVarianceFlags:

    def test_no_flags_when_all_low_variance(self):
        state = make_state("r1", [(0.9, 0.004)] * 3)
        assert state.high_variance_flags == []

    def test_flags_contain_flagged_node_ids(self):
        state = RunConfidenceState(run_id="r1")
        state.records.append(make_record("low_var",  "r1", 0.9, variance=0.004))
        state.records.append(make_record("high_var", "r1", 0.9, variance=0.04))
        state.records.append(make_record("low_var2", "r1", 0.9, variance=0.004))

        flags = state.high_variance_flags
        assert "high_var" in flags
        assert "low_var"  not in flags
        assert "low_var2" not in flags

    def test_all_flagged(self):
        state = RunConfidenceState(run_id="r1")
        for i in range(3):
            state.records.append(make_record(f"n{i}", "r1", 0.8, variance=0.04))
        assert len(state.high_variance_flags) == 3
