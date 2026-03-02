"""
tests/conftest.py
=================
Shared fixtures and helper functions for the test suite.

Helper convention
-----------------
make_record()      — creates a ConfidenceRecord with a single dimension,
                     calls compute_composite(), and returns it.
                     variance=0.004 → std≈0.063 < 0.15, so high_evaluator_variance
                     is False by default.  Pass variance=0.04 to get std=0.2 > 0.15.

make_state()       — creates a RunConfidenceState from a list of (mean, variance)
                     pairs, useful for policy tests that need a specific cumulative_mean.

plane_fixture()    — async pytest fixture that starts a ConfidencePlane and
                     stops it after the test.
"""

from __future__ import annotations

import pytest

from confidence_plane.collector import ConfidencePlane
from confidence_plane.policies import GatePolicy
from confidence_plane.records import (
    ConfidenceRecord,
    DimensionScore,
    EvalMethodology,
    RunConfidenceState,
)


# ---------------------------------------------------------------------------
# Record / state builders
# ---------------------------------------------------------------------------

def make_record(
    node_id: str,
    run_id: str,
    mean: float,
    variance: float = 0.004,         # std ≈ 0.063 — below high_evaluator_variance threshold
    weight: float = 1.0,
    source_reliability: float = 1.0,
    methodology: EvalMethodology = EvalMethodology.LLM_JUDGE,
) -> ConfidenceRecord:
    """
    Build a ConfidenceRecord with a single dimension and call compute_composite().

    The single-dimension simplification makes expected values easy to compute
    by hand:
        composite_mean     = mean
        composite_variance = (weight² · variance/source_reliability) / weight²
                           = variance / source_reliability
    """
    dim = DimensionScore(
        dimension="quality",
        mean=mean,
        variance=variance,
        weight=weight,
        methodology=methodology,
        source_reliability=source_reliability,
    )
    record = ConfidenceRecord(
        node_id=node_id,
        run_id=run_id,
        dimension_scores=[dim],
    )
    record.compute_composite()
    return record


def make_state(
    run_id: str,
    node_means_vars: list[tuple[float, float]],
) -> RunConfidenceState:
    """
    Build a RunConfidenceState from a list of (mean, variance) tuples.

    Each tuple produces one record with node_id="n{i}".
    """
    state = RunConfidenceState(run_id=run_id)
    for i, (mean, var) in enumerate(node_means_vars):
        state.records.append(make_record(f"n{i}", run_id, mean, variance=var))
    return state


# ---------------------------------------------------------------------------
# Async fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
async def plane():
    """A started ConfidencePlane with no policies (PassThrough fallback)."""
    p = ConfidencePlane()
    await p.start()
    yield p
    await p.stop()


@pytest.fixture
def make_plane_with_policies():
    """
    Factory fixture: returns a callable that creates a started ConfidencePlane
    with the given policies dict, yielding it via an async context manager.

    Usage in tests:
        async with make_plane_with_policies({"gate1": policy}) as p:
            ...
    """
    # We return a helper class that acts as an async context manager
    class _PlaneContext:
        def __init__(self, policies: dict[str, GatePolicy]) -> None:
            self._policies = policies
            self.plane: ConfidencePlane | None = None

        async def __aenter__(self) -> ConfidencePlane:
            self.plane = ConfidencePlane(self._policies)
            await self.plane.start()
            return self.plane

        async def __aexit__(self, *_) -> None:
            if self.plane is not None:
                await self.plane.stop()

    return _PlaneContext
