"""
confidence_plane
================
Framework-agnostic core for the Confidence Plane architecture.

Public surface
--------------
From records:
    EvalMethodology, DimensionScore, ConfidenceRecord, RunConfidenceState

From policies:
    GateAction, GateDecision, GatePolicy, PassThroughPolicy, ThresholdGatePolicy

From collector:
    ConfidencePlane
"""

from .records import (
    EvalMethodology,
    DimensionScore,
    ConfidenceRecord,
    RunConfidenceState,
)
from .policies import (
    GateAction,
    GateDecision,
    GatePolicy,
    PassThroughPolicy,
    ThresholdGatePolicy,
)
from .collector import ConfidencePlane
from .evaluator import RubricEvaluator
from .token_ledger import TokenLedger

__all__ = [
    # records
    "EvalMethodology",
    "DimensionScore",
    "ConfidenceRecord",
    "RunConfidenceState",
    # policies
    "GateAction",
    "GateDecision",
    "GatePolicy",
    "PassThroughPolicy",
    "ThresholdGatePolicy",
    # collector
    "ConfidencePlane",
    # evaluator
    "RubricEvaluator",
    # token tracking
    "TokenLedger",
]
