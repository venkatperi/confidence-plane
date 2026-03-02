"""
confidence_plane/token_ledger.py
==================================
Lightweight token-usage tracker for multi-node LLM pipelines.

Collects one TokenEntry per API call and partitions entries into two
categories for cost analysis:

  base              — generation calls (the pipeline's "real work"):
                      planner/generate, drafter/generate,
                      synthesizer/generate

  confidence_plane  — evaluator LLM-judge passes (the oversight layer):
                      <node>/eval_pass_<n>

Pricing table is hardcoded to the Anthropic public list price as of
2026-03-01.  Update MODEL_PRICING if rates change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Anthropic list pricing — USD per *million* tokens (2026-03-01)
# Source: https://platform.claude.com/docs/en/about-claude/pricing
# ---------------------------------------------------------------------------

MODEL_PRICING: dict[str, dict[str, float]] = {
    # generation nodes
    "claude-sonnet-4-6":          {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-5":          {"input": 3.00, "output": 15.00},
    # evaluator (LLM-judge passes)
    "claude-haiku-4-5-20251001":  {"input": 1.00, "output":  5.00},
    "claude-haiku-4-5":           {"input": 1.00, "output":  5.00},
    "claude-haiku-3-5-20241022":  {"input": 0.80, "output":  4.00},
}

_PER_TOKEN = 1_000_000  # pricing is per million tokens


def _cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price = MODEL_PRICING.get(model, {"input": 3.00, "output": 15.00})
    return (
        input_tokens  * price["input"]  / _PER_TOKEN
        + output_tokens * price["output"] / _PER_TOKEN
    )


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TokenEntry:
    """One API call's worth of token usage."""
    node_id:       str     # e.g. "planner", "drafter"
    call_type:     str     # "generate" | "eval_pass_1" | "eval_pass_2" | …
    model:         str
    input_tokens:  int
    output_tokens: int
    cost_usd:      float = field(init=False)
    category:      str   = field(init=False)   # "base" | "confidence_plane"

    def __post_init__(self) -> None:
        self.cost_usd = _cost(self.model, self.input_tokens, self.output_tokens)
        self.category = (
            "base" if self.call_type == "generate" else "confidence_plane"
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

class TokenLedger:
    """
    Collect TokenEntry objects across an entire pipeline run.

    Usage
    -----
    ledger = TokenLedger()

    # inside a node's LLM call:
    response = await client.messages.create(...)
    ledger.record("planner", "generate", model, response.usage)

    # inside the evaluator:
    ledger.record("planner", "eval_pass_1", model, response.usage)
    """

    def __init__(self) -> None:
        self._entries: list[TokenEntry] = []

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(
        self,
        node_id:   str,
        call_type: str,
        model:     str,
        usage:     Any,           # anthropic.types.Usage or compatible
    ) -> None:
        """Record one API call.  ``usage`` must have .input_tokens / .output_tokens."""
        entry = TokenEntry(
            node_id=node_id,
            call_type=call_type,
            model=model,
            input_tokens=int(usage.input_tokens),
            output_tokens=int(usage.output_tokens),
        )
        self._entries.append(entry)

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    @property
    def entries(self) -> list[TokenEntry]:
        return list(self._entries)

    def _by_category(self, cat: str) -> list[TokenEntry]:
        return [e for e in self._entries if e.category == cat]

    @property
    def base_entries(self) -> list[TokenEntry]:
        return self._by_category("base")

    @property
    def cp_entries(self) -> list[TokenEntry]:
        return self._by_category("confidence_plane")

    def _sum(self, entries: list[TokenEntry], attr: str) -> int | float:
        return sum(getattr(e, attr) for e in entries)

    # total tokens / cost across all calls
    @property
    def total_input_tokens(self) -> int:
        return int(self._sum(self._entries, "input_tokens"))

    @property
    def total_output_tokens(self) -> int:
        return int(self._sum(self._entries, "output_tokens"))

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return float(self._sum(self._entries, "cost_usd"))

    # base-only
    @property
    def base_input_tokens(self) -> int:
        return int(self._sum(self.base_entries, "input_tokens"))

    @property
    def base_output_tokens(self) -> int:
        return int(self._sum(self.base_entries, "output_tokens"))

    @property
    def base_cost_usd(self) -> float:
        return float(self._sum(self.base_entries, "cost_usd"))

    # confidence-plane-only
    @property
    def cp_input_tokens(self) -> int:
        return int(self._sum(self.cp_entries, "input_tokens"))

    @property
    def cp_output_tokens(self) -> int:
        return int(self._sum(self.cp_entries, "output_tokens"))

    @property
    def cp_cost_usd(self) -> float:
        return float(self._sum(self.cp_entries, "cost_usd"))

    # ------------------------------------------------------------------
    # Formatted tables
    # ------------------------------------------------------------------

    def call_table(self) -> str:
        """Per-call detail table (fixed-width)."""
        lines = [
            f"  {'Node':<14} {'Call':<16} {'Model':<28} {'In':>6} {'Out':>6} {'$':>8}",
            "  " + "─" * 84,
        ]
        for e in self._entries:
            model_short = e.model.replace("claude-", "")
            lines.append(
                f"  {e.node_id:<14} {e.call_type:<16} {model_short:<28}"
                f" {e.input_tokens:>6,} {e.output_tokens:>6,} ${e.cost_usd:>7.5f}"
            )
        return "\n".join(lines)

    def summary_table(self) -> str:
        """Two-row category summary."""
        lines = [
            f"  {'Category':<20} {'Input':>8} {'Output':>8} {'Total':>8} {'Cost USD':>10}",
            "  " + "─" * 60,
            f"  {'Base (generation)':<20}"
            f" {self.base_input_tokens:>8,}"
            f" {self.base_output_tokens:>8,}"
            f" {self.base_input_tokens+self.base_output_tokens:>8,}"
            f" ${self.base_cost_usd:>9.5f}",
            f"  {'Confidence Plane':<20}"
            f" {self.cp_input_tokens:>8,}"
            f" {self.cp_output_tokens:>8,}"
            f" {self.cp_input_tokens+self.cp_output_tokens:>8,}"
            f" ${self.cp_cost_usd:>9.5f}",
            "  " + "─" * 60,
            f"  {'TOTAL':<20}"
            f" {self.total_input_tokens:>8,}"
            f" {self.total_output_tokens:>8,}"
            f" {self.total_tokens:>8,}"
            f" ${self.total_cost_usd:>9.5f}",
        ]
        return "\n".join(lines)

    # machine-readable dict for the report
    def to_dict(self) -> dict:
        return {
            "entries": [
                {
                    "node_id":       e.node_id,
                    "call_type":     e.call_type,
                    "model":         e.model,
                    "category":      e.category,
                    "input_tokens":  e.input_tokens,
                    "output_tokens": e.output_tokens,
                    "cost_usd":      round(e.cost_usd, 6),
                }
                for e in self._entries
            ],
            "totals": {
                "base_input":   self.base_input_tokens,
                "base_output":  self.base_output_tokens,
                "base_cost":    round(self.base_cost_usd, 6),
                "cp_input":     self.cp_input_tokens,
                "cp_output":    self.cp_output_tokens,
                "cp_cost":      round(self.cp_cost_usd, 6),
                "total_input":  self.total_input_tokens,
                "total_output": self.total_output_tokens,
                "total_cost":   round(self.total_cost_usd, 6),
            },
        }
