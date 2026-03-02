"""
confidence_plane/adapters/semantic_kernel.py
=============================================
Semantic Kernel-specific wrappers.

This is the ONLY file in confidence_plane/ that imports from semantic_kernel.
Every other module in the package is framework-agnostic.  This boundary is
intentional: if the project migrates to a different agent framework, only
this file needs to change.

Two components
--------------
confidence_tracked()      — decorator for SK kernel functions (or any async
                            callable); wraps them to participate in confidence
                            plane tracking without modifying their interface

ConfidenceGatePlugin      — SK native plugin exposing check_gate() as a
                            @kernel_function so SK's planner can invoke gate
                            queries as tool calls

Design: run_id threading
------------------------
The confidence plane identifies records by run_id (a string identifying one
pipeline execution).  We thread run_id through the wrapper as a keyword
argument that is intercepted at the wrapper boundary and NOT forwarded to the
underlying function.  This keeps underlying functions clean — they don't need
to know about the confidence plane at all.

SK pattern: the pipeline passes run_id via KernelArguments when invoking
wrapped functions.  The wrapper extracts it, uses it for the record, and
calls the original function with the remaining arguments.

Paper §3.1: "The node wrapper is the only coupling point between the data
plane and the confidence plane.  Its overhead on the critical path is bounded
by await_record_processed(), not by full state recomputation."
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from typing import Any, Callable, Optional

from ..collector import ConfidencePlane
from ..policies import GateDecision, GatePolicy
from ..records import ConfidenceRecord

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional SK import — graceful stub for environments without SK installed
# ---------------------------------------------------------------------------
# The stub makes it possible to import this module (and test the logic) even
# when semantic-kernel is not in the environment.  This is important for CI
# pipelines that only install the lightweight core dependencies.

try:
    from semantic_kernel.functions import kernel_function as _sk_kernel_function
    _SK_AVAILABLE = True
except ImportError:  # pragma: no cover — only missing in minimal installs
    _SK_AVAILABLE = False

    def _sk_kernel_function(**kwargs: Any) -> Callable:  # type: ignore[misc]
        """No-op stub: makes ConfidenceGatePlugin importable without SK."""
        def decorator(func: Callable) -> Callable:
            return func
        return decorator


# ---------------------------------------------------------------------------
# confidence_tracked — the node wrapper decorator
# ---------------------------------------------------------------------------

def confidence_tracked(
    node_id:   str,
    plane:     ConfidencePlane,
    evaluator: Callable,
) -> Callable:
    """
    Decorator that wraps a Semantic Kernel kernel function (or any async
    callable) to participate in confidence plane tracking.

    The wrapper:
      1. Executes the original function with its normal arguments
      2. Calls evaluator(output, run_id) → ConfidenceRecord
      3. Stamps node_id and run_id on the record (authoritative source)
      4. Submits the record to the plane  (non-blocking)
      5. Awaits record-processed acknowledgment  (lightweight sync)
      6. Returns the original output unchanged

    Parameters
    ----------
    node_id : str
        Identifier for this node in the computation graph.  Set on the record
        by the decorator — the evaluator does not need to set it.
    plane : ConfidencePlane
        The running confidence plane instance.
    evaluator : Callable
        Signature: ``evaluator(output: Any, run_id: str) -> ConfidenceRecord``
        May be sync or async.  The evaluator should NOT set node_id or run_id
        on the record — the decorator overwrites them.

    run_id threading
    ----------------
    The wrapped function gains a ``run_id: str = "default_run"`` keyword-only
    argument.  This kwarg is captured by the wrapper and is NOT forwarded to
    the underlying function, keeping the function's own interface unchanged.

    SK usage::

        @confidence_tracked("planner", plane, my_evaluator)
        @kernel_function(description="Interpret research query")
        async def interpret_query(self, query: str) -> str:
            ...

        # Call with run_id via KernelArguments or directly:
        result = await interpret_query(query="...", run_id="run-001")

    Exception safety
    ----------------
    If the original function raises, no record is submitted.  A failed node
    cannot self-evaluate; the missing record will cause the cumulative_mean
    to drop naturally if the gate policy requires all nodes to contribute.
    """

    def decorator(func: Callable) -> Callable:

        @functools.wraps(func)
        async def wrapper(*args: Any, run_id: str = "default_run", **kwargs: Any) -> Any:
            # --- Step 1: Execute the original function ----------------------
            # run_id is NOT forwarded — the underlying function is unaware of
            # the confidence plane.
            output = await func(*args, **kwargs)

            # --- Step 2: Evaluate the output --------------------------------
            if asyncio.iscoroutinefunction(evaluator):
                record: ConfidenceRecord = await evaluator(output, run_id)
            else:
                record = evaluator(output, run_id)

            # --- Step 3: Stamp node_id and run_id ---------------------------
            # Overwrite whatever the evaluator may have set — the decorator
            # owns node identity; the evaluator owns dimension scores.
            record.node_id = node_id
            record.run_id  = run_id

            # --- Step 4: Submit (non-blocking) ------------------------------
            await plane.submit_record(record)

            # --- Step 5: Lightweight sync -----------------------------------
            # Waits only for RunConfidenceState to be updated, not for any
            # downstream gate evaluation.
            await plane.await_record_processed(record)

            # --- Step 6: Return output unchanged ----------------------------
            return output

        # Preserve SK kernel function metadata so SK's function discovery
        # still works after wrapping.  functools.wraps copies __dict__
        # (which includes SK's __kernel_function__ attribute if present),
        # but we add an explicit guard for safety.
        if hasattr(func, "__kernel_function__"):
            wrapper.__kernel_function__ = func.__kernel_function__  # type: ignore[attr-defined]

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# ConfidenceGatePlugin — SK native plugin for gate queries
# ---------------------------------------------------------------------------

class ConfidenceGatePlugin:
    """
    Semantic Kernel native plugin that exposes gate queries as a kernel function.

    SK's planner can invoke ``check_gate`` as a tool call.  The pipeline
    uses the returned JSON to make routing decisions (PROCEED / RECOVER /
    TERMINATE).

    Policies registered here are pushed into the ConfidencePlane so that
    ``plane.query_gate()`` can resolve them by gate_id.

    Usage::

        gate_plugin = ConfidenceGatePlugin(
            plane=plane,
            policies={
                "planning_gate":   ThresholdGatePolicy(0.75, 0.55, "planner"),
                "synthesis_gate":  ThresholdGatePolicy(0.72, 0.50, "planner"),
            },
        )
        kernel.add_plugin(gate_plugin, plugin_name="confidence_gate")

    Paper §4.1: "Gate nodes expose their query as a native SK function so
    that the planner can incorporate confidence checks into its reasoning
    trace without special-casing them."
    """

    def __init__(
        self,
        plane:    ConfidencePlane,
        policies: dict[str, GatePolicy],
    ) -> None:
        self._plane = plane
        # Push policies into the plane so query_gate() resolves them.
        # Using register_policy() keeps the access path clean.
        for gate_id, policy in policies.items():
            plane.register_policy(gate_id, policy)

    @_sk_kernel_function(
        name="check_gate",
        description=(
            "Query the confidence gate before proceeding to the next pipeline "
            "stage.  Returns a JSON-encoded GateDecision with action, reason, "
            "checkpoint_node_id, and explanation."
        ),
    )
    async def check_gate(self, run_id: str, gate_id: str) -> str:
        """
        Query the confidence plane gate and return a JSON decision string.

        Parameters
        ----------
        run_id : str
            The identifier of the current pipeline run.
        gate_id : str
            The identifier of the gate to query (must match a registered policy).

        Returns
        -------
        str
            JSON object with the following keys:

            action              — "proceed" | "retry" | "recover" | "terminate"
            reason              — one-line human-readable reason
            checkpoint_node_id  — node to backtrack to (RECOVER only; null otherwise)
            explanation         — detailed explanation for logging / audit
            has_trace           — whether a confidence trace is attached
            trace_length        — number of records in the trace

        Note: the full ConfidenceRecord trace is available via
        ``plane.get_run_state(run_id).records`` for detailed diagnostics.
        Full serialisation of records is omitted here because SK function
        return values flow through the planner's context window.
        """
        decision: GateDecision = await self._plane.query_gate(run_id, gate_id)

        log.info(
            "Gate %r → %s (run=%s)",
            gate_id, decision.action.value, run_id,
        )

        return json.dumps({
            "action":             decision.action.value,
            "reason":             decision.reason,
            "checkpoint_node_id": decision.checkpoint_node_id,
            "explanation":        decision.explanation,
            "has_trace":          decision.confidence_trace is not None,
            "trace_length": (
                len(decision.confidence_trace)
                if decision.confidence_trace is not None
                else 0
            ),
        })
