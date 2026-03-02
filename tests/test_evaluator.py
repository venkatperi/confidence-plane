"""
tests/test_evaluator.py
========================
Tests for RubricEvaluator.

All tests run in mock mode (MOCK_MODE is forced True) so no API calls are made.
Tests cover:
  - Rubric parsing (dimension names, weights, hard-gate detection)
  - Mock score generation (output shape, clamping)
  - Record assembly (methodology, dimension count, compute_composite called)
  - Hard-gate enforcement (flag forced below threshold, not forced above)
  - High-evaluator-variance via inter-pass spread
  - Single-pass variance is 0.0
  - evaluate() callable interface (async, returns ConfidenceRecord)
  - _parse_scores() validation (JSON parsing, clamping, error cases)
"""

from __future__ import annotations

import json
import statistics
import textwrap
from pathlib import Path

import pytest

from confidence_plane.evaluator import (
    RubricEvaluator,
    _parse_hard_gate,
    _parse_rubric,
)
from confidence_plane.records import EvalMethodology


# ===========================================================================
# Fixtures — minimal rubric files
# ===========================================================================

PLANNING_RUBRIC = Path(
    "demo/rubrics/planning.md"
)
CONTENT_RUBRIC = Path(
    "demo/rubrics/content_quality.md"
)
COHERENCE_RUBRIC = Path(
    "demo/rubrics/coherence.md"
)


@pytest.fixture
def minimal_rubric(tmp_path: Path) -> Path:
    """
    A minimal self-contained rubric with two dimensions and one hard gate.
    Weights sum to 1.0.
    """
    rubric = tmp_path / "test_rubric.md"
    rubric.write_text(
        textwrap.dedent("""\
            # Test Rubric

            ## Dimension 1: Constraint Identification

            **Weight: 0.60**

            Does the plan identify constraints?

            | Score | Criterion |
            |-------|-----------|
            | **1.0** | All constraints identified. |
            | **0.0** | No constraints identified. |

            ---

            ## Dimension 2: Assumption Explicitness

            **Weight: 0.40**

            Are assumptions explicit?

            | Score | Criterion |
            |-------|-----------|
            | **1.0** | All assumptions explicit. |
            | **0.0** | No assumptions stated. |

            > **Hard gate:** If Assumption Explicitness scores below **0.60**, the
            > evaluator must set `high_evaluator_variance = true`.

            ---

            ## Output Format

            ```json
            {
              "dimensions": {
                "constraint_identification": <float>,
                "assumption_explicitness":   <float>
              }
            }
            ```
        """),
        encoding="utf-8",
    )
    return rubric


@pytest.fixture
def evaluator(minimal_rubric: Path) -> RubricEvaluator:
    """Mock-mode evaluator using the minimal rubric."""
    return RubricEvaluator(
        rubric_path=minimal_rubric,
        node_id="test_node",
        mock_mode=True,
        mock_mean=0.85,
        mock_std=0.01,   # very tight → low inter-pass variance
        num_passes=3,
    )


# ===========================================================================
# Rubric parsing
# ===========================================================================

class TestParseRubric:

    def test_parses_planning_rubric_dimensions(self):
        _, weights = _parse_rubric(PLANNING_RUBRIC)
        assert "constraint_identification" in weights
        assert "assumption_explicitness"   in weights
        assert "goal_alignment"            in weights
        assert "source_strategy"           in weights

    def test_planning_weights_sum_to_one(self):
        _, weights = _parse_rubric(PLANNING_RUBRIC)
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_parses_content_quality_rubric(self):
        _, weights = _parse_rubric(CONTENT_RUBRIC)
        assert "factual_accuracy" in weights
        assert "coverage"         in weights
        assert "source_fidelity"  in weights
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_parses_coherence_rubric(self):
        _, weights = _parse_rubric(COHERENCE_RUBRIC)
        assert "cross_section_consistency"   in weights
        assert "original_question_alignment" in weights
        assert "recency_coverage"            in weights
        assert abs(sum(weights.values()) - 1.0) < 1e-6

    def test_parses_minimal_rubric_dimensions(self, minimal_rubric: Path):
        _, weights = _parse_rubric(minimal_rubric)
        assert set(weights.keys()) == {
            "constraint_identification",
            "assumption_explicitness",
        }

    def test_parses_minimal_rubric_weights(self, minimal_rubric: Path):
        _, weights = _parse_rubric(minimal_rubric)
        assert weights["constraint_identification"] == pytest.approx(0.60)
        assert weights["assumption_explicitness"]   == pytest.approx(0.40)

    def test_rubric_text_is_non_empty(self, minimal_rubric: Path):
        text, _ = _parse_rubric(minimal_rubric)
        assert len(text) > 100


class TestParseHardGate:

    def test_detects_planning_hard_gate(self):
        gates = _parse_hard_gate(PLANNING_RUBRIC)
        assert "assumption_explicitness" in gates
        assert gates["assumption_explicitness"] == pytest.approx(0.60)

    def test_no_hard_gate_in_content_quality(self):
        gates = _parse_hard_gate(CONTENT_RUBRIC)
        assert gates == {}

    def test_no_hard_gate_in_coherence(self):
        gates = _parse_hard_gate(COHERENCE_RUBRIC)
        assert gates == {}

    def test_detects_minimal_rubric_hard_gate(self, minimal_rubric: Path):
        gates = _parse_hard_gate(minimal_rubric)
        assert "assumption_explicitness" in gates
        assert gates["assumption_explicitness"] == pytest.approx(0.60)


# ===========================================================================
# RubricEvaluator construction
# ===========================================================================

class TestEvaluatorConstruction:

    def test_weights_populated(self, evaluator: RubricEvaluator):
        assert len(evaluator._weights) == 2

    def test_hard_gates_populated_from_rubric(self, evaluator: RubricEvaluator):
        assert "assumption_explicitness" in evaluator._hard_gates
        assert evaluator._hard_gates["assumption_explicitness"] == pytest.approx(0.60)

    def test_explicit_hard_gate_override_empty(self, minimal_rubric: Path):
        """Passing hard_gate_dims={} disables hard gates regardless of rubric."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric,
            node_id="n",
            mock_mode=True,
            hard_gate_dims={},
        )
        assert ev._hard_gates == {}

    def test_explicit_hard_gate_override_custom(self, minimal_rubric: Path):
        """Passing hard_gate_dims={"foo": 0.5} uses that instead of rubric."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric,
            node_id="n",
            mock_mode=True,
            hard_gate_dims={"foo": 0.5},
        )
        assert ev._hard_gates == {"foo": 0.5}

    def test_mock_mode_env_auto_detect(self, monkeypatch, minimal_rubric: Path):
        monkeypatch.setenv("MOCK_MODE", "true")
        ev = RubricEvaluator(rubric_path=minimal_rubric, node_id="n")
        assert ev._mock_mode is True

    def test_mock_mode_env_false(self, monkeypatch, minimal_rubric: Path):
        monkeypatch.setenv("MOCK_MODE", "false")
        ev = RubricEvaluator(rubric_path=minimal_rubric, node_id="n")
        assert ev._mock_mode is False


# ===========================================================================
# Mock score generation
# ===========================================================================

class TestMockScores:

    def test_returns_correct_number_of_passes(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        assert len(passes) == 3

    def test_each_pass_has_all_dimensions(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        dims = set(evaluator._weights.keys())
        for p in passes:
            assert set(p.keys()) == dims

    def test_scores_clamped_to_unit_interval(self, evaluator: RubricEvaluator):
        for _ in range(20):   # run multiple times to stress randomness
            passes = evaluator._mock_scores()
            for p in passes:
                for v in p.values():
                    assert 0.0 <= v <= 1.0

    def test_tight_std_produces_consistent_scores(self):
        """mock_std=0.001 → all three passes should be almost identical."""
        ev = RubricEvaluator(
            rubric_path=PLANNING_RUBRIC,
            node_id="n",
            mock_mode=True,
            mock_mean=0.80,
            mock_std=0.001,
            num_passes=3,
        )
        passes = ev._mock_scores()
        for dim in ev._weights:
            values = [p[dim] for p in passes]
            assert statistics.stdev(values) < 0.01


# ===========================================================================
# _parse_scores (JSON parsing)
# ===========================================================================

class TestParseScores:

    def test_parses_valid_json(self, evaluator: RubricEvaluator):
        raw = json.dumps({
            "dimensions": {
                "constraint_identification": 0.9,
                "assumption_explicitness":   0.7,
            }
        })
        scores = evaluator._parse_scores(raw, 0)
        assert scores["constraint_identification"] == pytest.approx(0.9)
        assert scores["assumption_explicitness"]   == pytest.approx(0.7)

    def test_strips_markdown_fencing(self, evaluator: RubricEvaluator):
        raw = '```json\n{"dimensions": {"constraint_identification": 0.8, "assumption_explicitness": 0.6}}\n```'
        scores = evaluator._parse_scores(raw, 0)
        assert scores["constraint_identification"] == pytest.approx(0.8)

    def test_clamps_above_one(self, evaluator: RubricEvaluator):
        raw = json.dumps({"dimensions": {"constraint_identification": 1.5, "assumption_explicitness": 0.5}})
        scores = evaluator._parse_scores(raw, 0)
        assert scores["constraint_identification"] == pytest.approx(1.0)

    def test_clamps_below_zero(self, evaluator: RubricEvaluator):
        raw = json.dumps({"dimensions": {"constraint_identification": -0.1, "assumption_explicitness": 0.5}})
        scores = evaluator._parse_scores(raw, 0)
        assert scores["constraint_identification"] == pytest.approx(0.0)

    def test_raises_on_invalid_json(self, evaluator: RubricEvaluator):
        with pytest.raises(ValueError, match="invalid JSON"):
            evaluator._parse_scores("not json", 0)

    def test_raises_on_missing_dimensions_key(self, evaluator: RubricEvaluator):
        with pytest.raises(ValueError, match="missing 'dimensions'"):
            evaluator._parse_scores('{"foo": 0.5}', 0)

    def test_raises_on_non_numeric_value(self, evaluator: RubricEvaluator):
        raw = json.dumps({"dimensions": {"constraint_identification": "high", "assumption_explicitness": 0.5}})
        with pytest.raises(ValueError, match="not numeric"):
            evaluator._parse_scores(raw, 0)


# ===========================================================================
# Record assembly
# ===========================================================================

class TestBuildRecord:

    def test_methodology_is_llm_judge(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        assert record.methodology == EvalMethodology.LLM_JUDGE

    def test_dimension_count_matches_rubric(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        assert len(record.dimension_scores) == len(evaluator._weights)

    def test_composite_mean_is_computed(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        assert record.composite_mean is not None
        assert 0.0 <= record.composite_mean <= 1.0

    def test_eval_pass_count_is_set(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        assert record.eval_pass_count == 3

    def test_rubric_version_is_set(self, evaluator: RubricEvaluator):
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        assert record.rubric_version == "test_rubric"

    def test_single_pass_variance_is_zero(self, minimal_rubric: Path):
        """With one pass, sample variance is undefined → should be 0.0."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric,
            node_id="n",
            mock_mode=True,
            num_passes=1,
        )
        passes = ev._mock_scores()
        record = ev._build_record(passes)
        for ds in record.dimension_scores:
            assert ds.variance == pytest.approx(0.0)

    def test_weights_applied_correctly(self, evaluator: RubricEvaluator):
        """Dimension weights in ConfidenceRecord match rubric weights."""
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        weight_map = {ds.dimension: ds.weight for ds in record.dimension_scores}
        assert weight_map["constraint_identification"] == pytest.approx(0.60)
        assert weight_map["assumption_explicitness"]   == pytest.approx(0.40)

    def test_node_and_run_id_are_pending(self, evaluator: RubricEvaluator):
        """Decorator stamps authoritative ids; evaluator must leave them as pending."""
        passes = evaluator._mock_scores()
        record = evaluator._build_record(passes)
        assert record.node_id == "__pending__"
        assert record.run_id  == "__pending__"


# ===========================================================================
# Hard-gate enforcement
# ===========================================================================

class TestHardGate:

    def _make_passes(
        self,
        ci_score: float,
        ae_score: float,
    ) -> list[dict[str, float]]:
        """Return three identical passes with fixed dimension scores."""
        return [
            {"constraint_identification": ci_score, "assumption_explicitness": ae_score}
        ] * 3

    def test_hard_gate_fires_below_threshold(
        self, minimal_rubric: Path
    ):
        """assumption_explicitness = 0.50 < 0.60 → high_evaluator_variance = True."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric, node_id="n", mock_mode=True,
        )
        passes = self._make_passes(ci_score=0.90, ae_score=0.50)
        record = ev._build_record(passes)
        assert record.high_evaluator_variance is True

    def test_hard_gate_does_not_fire_at_threshold(
        self, minimal_rubric: Path
    ):
        """assumption_explicitness = 0.60 is NOT below 0.60 → gate does not fire."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric, node_id="n", mock_mode=True,
        )
        passes = self._make_passes(ci_score=0.90, ae_score=0.60)
        record = ev._build_record(passes)
        # variance is 0 (identical passes), adjusted_std is 0 → not from variance
        # hard gate: 0.60 < 0.60 is False → should not be triggered
        assert record.high_evaluator_variance is False

    def test_hard_gate_fires_regardless_of_high_composite(
        self, minimal_rubric: Path
    ):
        """Even with an overall high score, the hard gate can still fire."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric, node_id="n", mock_mode=True,
        )
        # constraint_identification=1.0 (excellent) but assumption_explicitness=0.40 (bad)
        passes = self._make_passes(ci_score=1.0, ae_score=0.40)
        record = ev._build_record(passes)
        assert record.high_evaluator_variance is True

    def test_hard_gate_disabled_when_empty_override(
        self, minimal_rubric: Path
    ):
        """Explicit hard_gate_dims={} disables the hard gate."""
        ev = RubricEvaluator(
            rubric_path=minimal_rubric,
            node_id="n",
            mock_mode=True,
            hard_gate_dims={},
        )
        passes = self._make_passes(ci_score=0.90, ae_score=0.10)  # very low ae
        record = ev._build_record(passes)
        # No hard gate, no inter-pass variance → high_evaluator_variance should be False
        assert record.high_evaluator_variance is False

    def test_high_interpass_variance_triggers_flag_independently(
        self, minimal_rubric: Path
    ):
        """
        Without the hard gate, high inter-pass variance alone triggers
        high_evaluator_variance via compute_composite()'s adjusted_std check.

        source_reliability=0.90; adjusted_var = dim_var / 0.90
        For adjusted_std > 0.15: variance > 0.15² * 0.90 = 0.020
        """
        ev = RubricEvaluator(
            rubric_path=minimal_rubric,
            node_id="n",
            mock_mode=True,
            hard_gate_dims={},   # disable hard gate
        )
        # Three passes with very spread scores (std ≈ 0.40)
        high_var_passes = [
            {"constraint_identification": 0.90, "assumption_explicitness": 0.90},
            {"constraint_identification": 0.10, "assumption_explicitness": 0.10},
            {"constraint_identification": 0.90, "assumption_explicitness": 0.90},
        ]
        record = ev._build_record(high_var_passes)
        assert record.high_evaluator_variance is True


# ===========================================================================
# evaluate() async interface
# ===========================================================================

class TestEvaluateInterface:

    async def test_returns_confidence_record(self, evaluator: RubricEvaluator):
        from confidence_plane.records import ConfidenceRecord
        record = await evaluator.evaluate("some node output", run_id="r1")
        assert isinstance(record, ConfidenceRecord)

    async def test_string_output_works(self, evaluator: RubricEvaluator):
        record = await evaluator.evaluate("plan text here", run_id="r1")
        assert record.composite_mean is not None

    async def test_dict_output_is_serialised(self, evaluator: RubricEvaluator):
        output = {"sub_questions": ["q1", "q2"], "assumptions": ["a1"]}
        record = await evaluator.evaluate(output, run_id="r1")
        assert record.composite_mean is not None

    async def test_node_id_stays_pending(self, evaluator: RubricEvaluator):
        """confidence_tracked stamps node_id; evaluator must not pre-set it."""
        record = await evaluator.evaluate("output", run_id="r1")
        assert record.node_id == "__pending__"

    async def test_run_id_stays_pending(self, evaluator: RubricEvaluator):
        record = await evaluator.evaluate("output", run_id="r1")
        assert record.run_id == "__pending__"

    async def test_planning_rubric_evaluator(self):
        """Smoke test: planning rubric evaluator in mock mode returns valid record."""
        ev = RubricEvaluator(
            rubric_path=PLANNING_RUBRIC,
            node_id="planner",
            mock_mode=True,
            mock_mean=0.85,
            mock_std=0.03,
        )
        record = await ev.evaluate("research plan text", run_id="smoke-r1")
        assert len(record.dimension_scores) == 4
        assert record.composite_mean is not None

    async def test_content_quality_rubric_evaluator(self):
        """Smoke test: content quality rubric evaluator in mock mode."""
        ev = RubricEvaluator(
            rubric_path=CONTENT_RUBRIC,
            node_id="drafter",
            mock_mode=True,
        )
        record = await ev.evaluate("draft text section", run_id="smoke-r2")
        assert len(record.dimension_scores) == 3

    async def test_coherence_rubric_evaluator(self):
        """Smoke test: coherence rubric evaluator in mock mode."""
        ev = RubricEvaluator(
            rubric_path=COHERENCE_RUBRIC,
            node_id="synthesizer",
            mock_mode=True,
        )
        record = await ev.evaluate("final synthesised report", run_id="smoke-r3")
        assert len(record.dimension_scores) == 3
