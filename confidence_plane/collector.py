"""
confidence_plane/collector.py
================================
The async confidence plane service.

Architecture: async/sync duality
---------------------------------
The confidence plane runs *asynchronously* with the data plane by default.
Nodes emit ConfidenceRecords and continue immediately; the plane processes
them in a background asyncio task.  The plane only *synchronizes* — blocking
the data plane — at designated confidence gates.

This module implements that duality with two primitives:

  submit_record()          — non-blocking emission (fire and continue)
  await_record_processed() — lightweight per-record sync (resolves after
                             the record has been incorporated into
                             RunConfidenceState, not before)

And the gate synchronization point:

  query_gate()             — flushes the queue (asyncio.Queue.join()) then
                             calls the gate policy; this is the ONLY call
                             on the critical path that waits for full state

Paper §3.1:  "The confidence plane is decoupled from the data plane by
default.  Synchronization occurs exclusively at gate nodes, where accumulated
uncertainty must inform a routing decision."

Synchronization mechanism
--------------------------
We use asyncio.Queue.join() for gate flushing and per-record asyncio.Event
objects for await_record_processed().  asyncio.sleep() is deliberately NOT
used — event-based signaling is instantaneous and deterministic.

Concurrency model
-----------------
Everything runs in a single asyncio event loop (single thread).  No locks
are needed on _states or _record_events because the processing loop and
callers are all coroutines in the same loop.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from .policies import GateAction, GateDecision, GatePolicy, PassThroughPolicy
from .records import ConfidenceRecord, RunConfidenceState

log = logging.getLogger(__name__)


class ConfidencePlane:
    """
    The central async service that accumulates ConfidenceRecords and answers
    gate queries.

    Lifecycle
    ---------
    1. Instantiate with a dict of gate_id → GatePolicy
    2. await plane.start()      — starts background processing loop
    3. … run pipeline …
    4. await plane.stop()       — cancels processing loop

    Multiple runs (by run_id) are tracked concurrently.  Records for different
    runs are accumulated independently; gate queries are always scoped to a
    single run_id.
    """

    def __init__(self, policies: Optional[dict[str, GatePolicy]] = None) -> None:
        # gate_id → GatePolicy; missing keys fall back to PassThroughPolicy
        self._policies: dict[str, GatePolicy] = policies or {}

        # Unbounded queue: put() on an unbounded asyncio.Queue never blocks,
        # so submit_record() returns immediately after enqueuing.
        # Each item is a (ConfidenceRecord, record_key) tuple; the key is used
        # to signal the per-record completion event.
        self._queue: asyncio.Queue[tuple[ConfidenceRecord, str]] = asyncio.Queue()

        # run_id → accumulated state
        self._states: dict[str, RunConfidenceState] = {}

        # Per-record completion events.  Keyed by _record_key(record).
        # The processing loop sets the event after appending the record to state;
        # await_record_processed() waits on it.
        self._record_events: dict[str, asyncio.Event] = {}

        self._processing_task: Optional[asyncio.Task] = None  # type: ignore[type-arg]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def submit_record(self, record: ConfidenceRecord) -> None:
        """
        Enqueue a ConfidenceRecord for asynchronous processing.

        Non-blocking: this coroutine returns as soon as the item is placed
        in the queue, without waiting for it to be processed.  On an unbounded
        asyncio.Queue, put() completes in O(1) with no suspension.

        Paper §3.1: "Nodes emit confidence records and proceed without
        waiting for the plane to process them."
        """
        key = self._record_key(record)
        event = asyncio.Event()
        self._record_events[key] = event
        # put() on an unbounded queue never blocks; the await is a no-op yield
        await self._queue.put((record, key))

    async def await_record_processed(self, record: ConfidenceRecord) -> None:
        """
        Wait until *this specific record* has been incorporated into
        RunConfidenceState.

        This is the lightweight synchronization cost on the critical path for
        non-gate nodes.  It resolves as soon as the processing loop has
        appended the record and set the per-record event — which is fast
        because record processing is synchronous (no I/O in the hot path).

        Why this exists: the node wrapper needs to know the plane has seen
        the record before returning to the orchestrator, so that a subsequent
        gate query on the same run reflects this node's contribution.

        Paper §3.1: "The node wrapper awaits record acknowledgment before
        returning to the orchestrator.  This satisfies the lockstep requirement
        at gate evaluation time with minimum latency."
        """
        key = self._record_key(record)
        event = self._record_events.get(key)
        if event is not None:
            await event.wait()

    async def query_gate(self, run_id: str, gate_id: str) -> GateDecision:
        """
        Synchronize with the data plane and evaluate the gate policy.

        Steps:
          1. await self._queue.join()       — flush: wait until every queued
             record has been processed and task_done() called.  This is the
             synchronization point described in paper §3.1.
          2. Look up the gate policy for gate_id.
          3. Call policy.evaluate(state) and return the decision.

        asyncio.Queue.join() semantics: returns immediately if the queue is
        already empty; otherwise waits until all outstanding items have been
        acknowledged with task_done().  This is exactly the "flush then read"
        pattern we need.

        Paper §3.1: "Gate nodes synchronously query the plane, which flushes
        all pending records before evaluating the policy."
        """
        if self._processing_task is None:
            raise RuntimeError(
                "ConfidencePlane must be started before querying gates.  "
                "Call `await plane.start()` first."
            )

        # Flush: wait for the background processor to drain the queue
        await self._queue.join()

        state  = self._states.get(run_id)
        policy = self._policies.get(gate_id, PassThroughPolicy())

        if state is None:
            # No records for this run — proceed with an informational note
            log.warning(
                "query_gate: no records found for run_id=%r gate_id=%r; "
                "defaulting to PROCEED",
                run_id, gate_id,
            )
            return GateDecision(
                action=GateAction.PROCEED,
                reason=f"No confidence records for run '{run_id}'",
                explanation=(
                    "Gate evaluated with empty state.  Either no nodes have "
                    "emitted records yet, or run_id is incorrect."
                ),
            )

        return policy.evaluate(state)

    def get_run_state(self, run_id: str) -> Optional[RunConfidenceState]:
        """Return the current RunConfidenceState for run_id, or None."""
        return self._states.get(run_id)

    def register_policy(self, gate_id: str, policy: GatePolicy) -> None:
        """
        Register a gate policy after construction.

        Convenience method used by ConfidenceGatePlugin to attach policies
        without requiring them to be known at ConfidencePlane construction time.
        """
        self._policies[gate_id] = policy

    async def start(self) -> None:
        """
        Start the background record-processing loop.

        Idempotent: calling start() on an already-running plane is a no-op.
        """
        if self._processing_task is not None:
            return
        self._processing_task = asyncio.create_task(
            self._processing_loop(), name="confidence-plane-processor"
        )
        log.debug("ConfidencePlane started")

    async def stop(self) -> None:
        """
        Cancel the background processing loop and wait for it to exit.

        After stop(), the plane can no longer process new records.  Call
        start() to restart (e.g., between test cases).
        """
        if self._processing_task is None:
            return
        self._processing_task.cancel()
        try:
            await self._processing_task
        except asyncio.CancelledError:
            pass
        self._processing_task = None
        log.debug("ConfidencePlane stopped")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _record_key(record: ConfidenceRecord) -> str:
        """
        Stable identity string for a record instance.

        We incorporate timestamp to distinguish records from the same node
        in the same run (e.g., after a retry).  Timestamp has sub-microsecond
        resolution from time.time() so collisions are negligible in practice.
        """
        return f"{record.run_id}:{record.node_id}:{record.timestamp}"

    async def _processing_loop(self) -> None:
        """
        Background coroutine that drains the queue and updates run states.

        Design notes:
        - CancelledError at `await self._queue.get()` means no item was
          dequeued, so task_done() must NOT be called — we just break.
        - CancelledError or any other exception after get() means an item
          WAS dequeued; task_done() MUST be called (via finally) to avoid
          queue.join() hanging forever.
        - Record processing is synchronous (pure dict/list operations) so
          CancelledError will not be raised mid-processing.
        """
        while True:
            # Wait for the next item.  CancelledError here → clean shutdown.
            try:
                record, key = await self._queue.get()
            except asyncio.CancelledError:
                break

            # Process the record.  Use try/finally to guarantee task_done().
            try:
                self._process_record(record)

                # Signal the per-record event so await_record_processed() unblocks
                event = self._record_events.get(key)
                if event is not None:
                    event.set()

            except Exception:
                log.exception(
                    "Unexpected error processing record node_id=%r run_id=%r",
                    record.node_id, record.run_id,
                )
                # Still set the event so await_record_processed() doesn't hang
                event = self._record_events.get(key)
                if event is not None:
                    event.set()
            finally:
                # Required for queue.join() to return correctly
                self._queue.task_done()

    def _process_record(self, record: ConfidenceRecord) -> None:
        """
        Append record to the appropriate RunConfidenceState.

        Pure synchronous logic — no I/O, no awaits.  This is intentional:
        keeping the hot path synchronous means CancelledError cannot be raised
        mid-update, so state is always consistent after each task_done().
        """
        if record.run_id not in self._states:
            self._states[record.run_id] = RunConfidenceState(run_id=record.run_id)
        self._states[record.run_id].records.append(record)
        log.debug(
            "Processed record node_id=%r run_id=%r composite_mean=%.4f",
            record.node_id, record.run_id, record.composite_mean,
        )
