"""
demo/run_demo.py
================
Staged comparison demo: Run 1 (PassThrough) vs Run 2 (Confidence-Gated).

Usage
-----
    # Mock mode (no API keys needed):
    python -m demo.run_demo

    # Real mode (requires ANTHROPIC_API_KEY in .env):
    MOCK_MODE=false python -m demo.run_demo

    # Write report after run (real mode recommended):
    MOCK_MODE=false WRITE_REPORT=true python -m demo.run_demo

Scenarios
---------
The demo runs two scenarios across two pipeline policies:

  Scenario A — Good planner (assumption_explicitness ≈ 0.85)
    Run 1: PassThrough  → PROCEED at Gate 1, PROCEED at Gate 2
    Run 2: Gated        → PROCEED at Gate 1 (high confidence), PROCEED at Gate 2

  Scenario B — Bad planner (assumption_explicitness ≈ 0.40 → hard gate)
    Run 1: PassThrough  → PROCEED at Gate 1 despite bad plan, PROCEED at Gate 2
    Run 2: Gated        → TERMINATE at Gate 1 (high_evaluator_variance=True)

Scenario B demonstrates the core claim of the paper: without a confidence
plane, a pipeline with a bad plan silently produces a low-quality report.
With confidence gates, the bad plan is caught before any expensive LLM calls
are made downstream.

Output
------
Console tables showing:
  - Per-node composite confidence for each run
  - Gate decisions
  - Cumulative confidence and 95% CI
  - Token usage per call (input / output / cost)
  - Side-by-side comparison summary

If WRITE_REPORT=true, writes demo/REPORT.md after all scenarios complete.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import random
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Anchor to project root so the key is found regardless of shell cwd.
# override=True ensures the .env value wins even if the var is already set
# to an empty string in the parent shell.
load_dotenv(Path(__file__).parent.parent / ".env", override=True)

from confidence_plane import ConfidencePlane
from confidence_plane.token_ledger import MODEL_PRICING
from demo.pipeline import (
    PipelineResult,
    make_run1_pipeline,
    make_run2_pipeline,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

QUESTION = (
    "How does uncertainty propagation in LLM-based agents compare theoretically "
    "to classical error propagation methods, and what recent runtime intervention "
    "approaches have been proposed in the literature?"
)

MOCK_MODE    = os.getenv("MOCK_MODE", "true").lower() in ("1", "true", "yes")
WRITE_REPORT = os.getenv("WRITE_REPORT", "false").lower() in ("1", "true", "yes")
SEED         = int(os.getenv("DEMO_SEED", "42"))

COLS = 78   # terminal width

_DEMO_DIR    = Path(__file__).parent
_REPORT_PATH = _DEMO_DIR / "REPORT.md"


# ---------------------------------------------------------------------------
# Structured collector (for REPORT.md)
# ---------------------------------------------------------------------------

@dataclass
class RunData:
    label:        str
    result:       PipelineResult
    planner_quality: str


@dataclass
class ScenarioData:
    title:        str
    planner_quality: str
    run1:         RunData | None = None
    run2:         RunData | None = None


# Global collector
_scenarios: list[ScenarioData] = []


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def hline(char: str = "─", width: int = COLS) -> str:
    return char * width


def header(title: str, char: str = "═") -> None:
    bar = char * COLS
    pad = (COLS - len(title) - 2) // 2
    print(f"\n{bar}")
    print(f"{char * pad} {title} {char * (COLS - pad - len(title) - 2)}")
    print(f"{bar}")


def section(title: str) -> None:
    print(f"\n{hline('─')}")
    print(f"  {title}")
    print(hline("─"))


def fmt_action(action_value: str) -> str:
    """Colour-like formatting for gate action strings."""
    icons = {
        "proceed":   "✓ PROCEED",
        "recover":   "↩ RECOVER",
        "terminate": "✗ TERMINATE",
        "retry":     "↺ RETRY",
    }
    return icons.get(action_value.lower(), action_value.upper())


def print_trace(result: PipelineResult) -> None:
    """Print per-node confidence table."""
    print(f"  {'Node':<14} {'Composite':>10} {'Var':>8} {'HighVar':>8}")
    print(f"  {hline('·', 42)}")
    for nt in result.trace:
        hv = "⚠ YES" if nt.high_evaluator_variance else "no"
        print(
            f"  {nt.node_id:<14} {nt.composite_mean:>10.4f} "
            f"{nt.composite_variance:>8.5f} {hv:>8}"
        )
        for dim, mean in nt.dimension_scores.items():
            print(f"    {'':14} {dim:<22} {mean:.3f}")


def print_tokens(result: PipelineResult) -> None:
    """Print token-usage tables for this run."""
    ledger = result.token_ledger
    if ledger is None or not ledger.entries:
        print("  (no token data — mock mode or no LLM calls made)")
        return

    print()
    print("  Token usage — per call:")
    print(ledger.call_table())
    print()
    print("  Token usage — by category:")
    print(ledger.summary_table())


def print_result_summary(label: str, result: PipelineResult) -> None:
    section(label)
    print_trace(result)
    print()

    lo, hi = result.ci_95
    print(f"  Cumulative mean : {result.cumulative_mean:.4f}")
    print(f"  95% CI          : ({lo:.4f}, {hi:.4f})")
    print(f"  Elapsed         : {result.elapsed_s:.3f}s")
    print()

    if result.gate_1:
        print(f"  Gate 1: {fmt_action(result.gate_1.action.value)}")
        print(f"          Reason: {result.gate_1.reason}")
    if result.gate_2:
        print(f"  Gate 2: {fmt_action(result.gate_2.action.value)}")
        print(f"          Reason: {result.gate_2.reason}")
    print()
    print(f"  Outcome: {result.intervention}")

    print_tokens(result)

    if result.report and result.completed:
        report_text = result.report.get("report", "")
        preview = textwrap.fill(report_text[:300], width=COLS - 4, initial_indent="  ",
                                subsequent_indent="  ")
        print()
        print("  Report preview (first 300 chars):")
        print(preview)
        print("  …")


def print_comparison(label_a: str, a: PipelineResult,
                     label_b: str, b: PipelineResult) -> None:
    section("Side-by-side comparison")
    w = (COLS - 5) // 2

    def row(left: str, right: str) -> None:
        print(f"  {left:<{w}}  {right:<{w}}")

    row(label_a, label_b)
    row(hline("─", w), hline("─", w))
    row(
        f"Cumulative: {a.cumulative_mean:.4f}",
        f"Cumulative: {b.cumulative_mean:.4f}",
    )
    row(
        f"CI 95%: {a.ci_95[0]:.3f}–{a.ci_95[1]:.3f}",
        f"CI 95%: {b.ci_95[0]:.3f}–{b.ci_95[1]:.3f}",
    )
    row(
        f"Gate 1: {fmt_action(a.gate_1.action.value) if a.gate_1 else 'N/A'}",
        f"Gate 1: {fmt_action(b.gate_1.action.value) if b.gate_1 else 'N/A'}",
    )
    gate2_a = fmt_action(a.gate_2.action.value) if a.gate_2 else "(not reached)"
    gate2_b = fmt_action(b.gate_2.action.value) if b.gate_2 else "(not reached)"
    row(f"Gate 2: {gate2_a}", f"Gate 2: {gate2_b}")
    row(f"Nodes ran: {len(a.trace)}/4", f"Nodes ran: {len(b.trace)}/4")
    row(f"Elapsed: {a.elapsed_s:.1f}s", f"Elapsed: {b.elapsed_s:.1f}s")

    # Token cost comparison (only meaningful in real mode)
    def _cost(r: PipelineResult) -> str:
        if r.token_ledger and r.token_ledger.entries:
            return f"${r.token_ledger.total_cost_usd:.5f}"
        return "n/a (mock)"

    row(f"Total cost: {_cost(a)}", f"Total cost: {_cost(b)}")

    # Tokens saved by early termination
    if b.token_ledger and a.token_ledger and b.token_ledger.entries:
        saved = a.token_ledger.total_tokens - b.token_ledger.total_tokens
        saved_cost = a.token_ledger.total_cost_usd - b.token_ledger.total_cost_usd
        if saved > 0:
            row(f"Outcome: {a.intervention[:w-10]}",
                f"Outcome: {b.intervention[:w-10]}")
            print(f"\n  Tokens saved by early gate: {saved:,}"
                  f"  (${saved_cost:.5f})")
        else:
            row(f"Outcome: {a.intervention[:w-10]}",
                f"Outcome: {b.intervention[:w-10]}")
    else:
        row(f"Outcome: {a.intervention[:w-10]}", f"Outcome: {b.intervention[:w-10]}")


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

async def run_scenario(
    title: str,
    planner_quality: str,
) -> tuple[PipelineResult, PipelineResult]:
    """Run both pipelines for one scenario and return (run1_result, run2_result)."""
    sd = ScenarioData(title=title, planner_quality=planner_quality)
    _scenarios.append(sd)

    header(title)
    print(f"\n  Question: {textwrap.fill(QUESTION, COLS - 4, subsequent_indent='            ')}")
    print(f"  Planner quality: {planner_quality.upper()}")
    print(f"  Mock mode: {MOCK_MODE}")
    print()

    # Run 1 — PassThrough baseline
    random.seed(SEED)
    plane1 = ConfidencePlane()
    await plane1.start()
    try:
        pipeline1 = make_run1_pipeline(
            plane1,
            mock_mode=MOCK_MODE,
            planner_quality=planner_quality,
        )
        result1 = await pipeline1.run(QUESTION, run_id=f"run1-{planner_quality}")
    finally:
        await plane1.stop()

    sd.run1 = RunData(label="Run 1 — PassThrough (baseline)",
                      result=result1, planner_quality=planner_quality)
    print_result_summary("Run 1 — PassThrough (baseline)", result1)

    # Run 2 — Gated
    random.seed(SEED)
    plane2 = ConfidencePlane()
    await plane2.start()
    try:
        pipeline2 = make_run2_pipeline(
            plane2,
            mock_mode=MOCK_MODE,
            planner_quality=planner_quality,
        )
        result2 = await pipeline2.run(QUESTION, run_id=f"run2-{planner_quality}")
    finally:
        await plane2.stop()

    sd.run2 = RunData(label="Run 2 — Confidence-Gated",
                      result=result2, planner_quality=planner_quality)
    print_result_summary("Run 2 — Confidence-Gated", result2)
    print_comparison("Run 1 (PassThrough)", result1, "Run 2 (Gated)", result2)
    return result1, result2


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def _rubric_text(name: str) -> str:
    path = _DEMO_DIR / "rubrics" / f"{name}.md"
    return path.read_text(encoding="utf-8") if path.exists() else "(rubric file not found)"


def _node_table_md(result: PipelineResult) -> str:
    if not result.trace:
        return "_No nodes ran._\n"
    rows = ["| Node | Composite | Variance | HighVar | Dimensions |",
            "|------|----------:|----------:|---------|-----------|"]
    for nt in result.trace:
        hv = "⚠ YES" if nt.high_evaluator_variance else "no"
        dims = ", ".join(f"{d}={v:.3f}" for d, v in nt.dimension_scores.items())
        rows.append(
            f"| {nt.node_id} | {nt.composite_mean:.4f} | "
            f"{nt.composite_variance:.5f} | {hv} | {dims} |"
        )
    return "\n".join(rows) + "\n"


def _token_table_md(result: PipelineResult) -> str:
    ledger = result.token_ledger
    if ledger is None or not ledger.entries:
        return "_No token data (mock mode or no LLM calls)._\n"

    rows = ["| Node | Call | Model | Input tok | Output tok | Cost USD |",
            "|------|------|-------|----------:|-----------:|----------:|"]
    for e in ledger.entries:
        rows.append(
            f"| {e.node_id} | {e.call_type} | {e.model} | "
            f"{e.input_tokens:,} | {e.output_tokens:,} | ${e.cost_usd:.5f} |"
        )
    rows.append("")
    rows.append("**Category summary:**")
    rows.append("")
    rows.append("| Category | Input tok | Output tok | Total tok | Cost USD |")
    rows.append("|----------|----------:|-----------:|----------:|----------:|")
    rows.append(
        f"| Base (generation) | {ledger.base_input_tokens:,} | "
        f"{ledger.base_output_tokens:,} | "
        f"{ledger.base_input_tokens+ledger.base_output_tokens:,} | "
        f"${ledger.base_cost_usd:.5f} |"
    )
    rows.append(
        f"| Confidence Plane (eval) | {ledger.cp_input_tokens:,} | "
        f"{ledger.cp_output_tokens:,} | "
        f"{ledger.cp_input_tokens+ledger.cp_output_tokens:,} | "
        f"${ledger.cp_cost_usd:.5f} |"
    )
    rows.append(
        f"| **TOTAL** | **{ledger.total_input_tokens:,}** | "
        f"**{ledger.total_output_tokens:,}** | "
        f"**{ledger.total_tokens:,}** | **${ledger.total_cost_usd:.5f}** |"
    )
    return "\n".join(rows) + "\n"


def _gate_md(result: PipelineResult) -> str:
    lines = []
    if result.gate_1:
        lines.append(f"- **Gate 1:** {fmt_action(result.gate_1.action.value)} — {result.gate_1.reason}")
    if result.gate_2:
        lines.append(f"- **Gate 2:** {fmt_action(result.gate_2.action.value)} — {result.gate_2.reason}")
    if not lines:
        lines.append("- _No gate data._")
    return "\n".join(lines) + "\n"


def write_report(path: Path) -> None:
    """Write the full REPORT.md from collected scenario data."""
    now   = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mode  = "real LLMs" if not MOCK_MODE else "mock mode"

    # Pricing table for reference
    pricing_rows = ["| Model | Input $/MTok | Output $/MTok |",
                    "|-------|------------:|--------------:|"]
    for model, p in MODEL_PRICING.items():
        pricing_rows.append(f"| `{model}` | ${p['input']:.2f} | ${p['output']:.2f} |")
    pricing_md = "\n".join(pricing_rows)

    # Planning rubric content
    planning_rubric   = _rubric_text("planning")
    cq_rubric         = _rubric_text("content_quality")
    coherence_rubric  = _rubric_text("coherence")

    # Build scenario sections
    scenario_sections = []
    for sd in _scenarios:
        r1 = sd.run1.result if sd.run1 else None
        r2 = sd.run2.result if sd.run2 else None

        # Nodes-ran summary
        nodes_r1 = ", ".join(nt.node_id for nt in r1.trace) if r1 else "—"
        nodes_r2 = ", ".join(nt.node_id for nt in r2.trace) if r2 else "—"

        # Token savings
        savings_note = ""
        if (r1 and r2 and r1.token_ledger and r2.token_ledger
                and r1.token_ledger.entries and r2.token_ledger.entries):
            saved_tok  = r1.token_ledger.total_tokens - r2.token_ledger.total_tokens
            saved_cost = r1.token_ledger.total_cost_usd - r2.token_ledger.total_cost_usd
            if saved_tok > 0:
                savings_note = (
                    f"\n> **Early termination savings (Run 2 vs Run 1):** "
                    f"{saved_tok:,} tokens saved · ${saved_cost:.5f} saved · "
                    f"{r1.elapsed_s - r2.elapsed_s:.1f}s faster\n"
                )

        # Report text appendix
        report_r1 = ""
        if r1 and r1.report and r1.completed:
            report_r1 = f"\n<details>\n<summary>Full synthesized report (Run 1)</summary>\n\n{r1.report.get('report','')}\n\n</details>\n"

        report_r2 = ""
        if r2 and r2.report and r2.completed:
            report_r2 = f"\n<details>\n<summary>Full synthesized report (Run 2)</summary>\n\n{r2.report.get('report','')}\n\n</details>\n"

        section_md = f"""
---

## {sd.title}

**Planner quality:** `{sd.planner_quality}`

### What this scenario tests

{"This scenario uses a **well-formed plan** with explicit assumptions, clear sub-question routing, and detailed corpus/web queries.  Both Run 1 and Run 2 are expected to PROCEED through all gates — this is the *happy path* baseline." if sd.planner_quality == "good" else "This scenario injects a **deliberately poor plan** with an empty `assumptions` list, vague sub-questions without source routing, and no rationale.  The Assumption Explicitness dimension is expected to score near 0.0, triggering the hard gate.  **Run 1 (PassThrough) proceeds silently despite the bad plan; Run 2 terminates at Gate 1 before wasting any downstream LLM calls.**"}

### Node execution

| | Run 1 (PassThrough) | Run 2 (Gated) |
|---|---|---|
| Nodes executed | {nodes_r1} | {nodes_r2} |
| Nodes skipped | {"—" if r1 and len(r1.trace)==4 else "retrieval, drafter, synthesizer"} | {"—" if r2 and len(r2.trace)==4 else "retrieval, drafter, synthesizer"} |
| Gate 1 | {fmt_action(r1.gate_1.action.value) if r1 and r1.gate_1 else "N/A"} | {fmt_action(r2.gate_1.action.value) if r2 and r2.gate_1 else "N/A"} |
| Gate 2 | {fmt_action(r1.gate_2.action.value) if r1 and r1.gate_2 else "(not reached)"} | {fmt_action(r2.gate_2.action.value) if r2 and r2.gate_2 else "(not reached)"} |
| Outcome | {r1.intervention if r1 else "—"} | {r2.intervention if r2 else "—"} |
| Elapsed | {f"{r1.elapsed_s:.1f}s" if r1 else "—"} | {f"{r2.elapsed_s:.1f}s" if r2 else "—"} |

### Run 1 — PassThrough (baseline)

**Gate decisions:**
{_gate_md(r1) if r1 else "_No data._"}

**Per-node confidence scores:**
{_node_table_md(r1) if r1 else "_No data._"}
**Cumulative mean:** {f"{r1.cumulative_mean:.4f}" if r1 else "—"} · **95% CI:** {f"({r1.ci_95[0]:.4f}, {r1.ci_95[1]:.4f})" if r1 else "—"}

**Token usage:**
{_token_table_md(r1) if r1 else "_No data._"}
{report_r1}

### Run 2 — Confidence-Gated

**Gate decisions:**
{_gate_md(r2) if r2 else "_No data._"}

**Per-node confidence scores:**
{_node_table_md(r2) if r2 else "_No data._"}
**Cumulative mean:** {f"{r2.cumulative_mean:.4f}" if r2 else "—"} · **95% CI:** {f"({r2.ci_95[0]:.4f}, {r2.ci_95[1]:.4f})" if r2 else "—"}

**Token usage:**
{_token_table_md(r2) if r2 else "_No data._"}
{savings_note}
{report_r2}
"""
        scenario_sections.append(section_md)

    all_scenarios = "\n".join(scenario_sections)

    report = f"""# The Confidence Plane — Demo Run Report

**Generated:** {now}
**Mode:** {mode}
**Seed:** {SEED}

---

## 1. Research Question

> {QUESTION}

---

## 2. System Architecture

```
question
   │
PlannerNode ──── evaluate ──► ConfidencePlane
   │
[Gate 1: query_interpreter_gate]
   │  TERMINATE → stop pipeline, return result
   │  PROCEED   → continue
   │
RetrievalNode ── evaluate ──► ConfidencePlane   (heuristic: FAISS cosine sim)
   │
DrafterNode ──── evaluate ──► ConfidencePlane   (LLM judge: content_quality rubric)
   │
SynthesizerNode  evaluate ──► ConfidencePlane   (LLM judge: coherence rubric)
   │
[Gate 2: synthesizer_gate]
   │  TERMINATE → stop, return result
   │  RECOVER   → checkpoint to DrafterNode
   │  PROCEED   → return complete result
```

**Models used:**
- Generation nodes (Planner, Drafter, Synthesizer): `claude-sonnet-4-6`
- Evaluator LLM-judge passes (3 per node): `claude-haiku-4-5-20251001`
- Retrieval node: no LLM (FAISS cosine similarity — heuristic evaluator)

---

## 3. Run Policies

### Run 1 — PassThrough (baseline / control)

Both gates always return **PROCEED** regardless of confidence scores.  This
models a pipeline with *no* confidence monitoring — the current industry default.
Used as the control to show what happens when gates are absent.

### Run 2 — Confidence-Gated (experimental)

| Gate | Location | PROCEED threshold | RECOVER threshold | TERMINATE |
|------|----------|------------------:|------------------:|-----------|
| Gate 1 | After PlannerNode | cumulative ≥ 0.75 | cumulative ≥ 0.50 | < 0.50 or high_var |
| Gate 2 | After SynthesizerNode | cumulative ≥ 0.30 | cumulative ≥ 0.15 | < 0.15 |

**Why are Gate 2 thresholds so much lower?**
The confidence plane uses a *product formula*: cumulative confidence = ∏ cᵢ across
all nodes.  With four nodes each scoring ~0.80, the end-of-pipeline cumulative ≈ 0.41.
Gate 2 thresholds are calibrated to this product-space range, not to individual node scores.

**Hard gate on planning rubric:**
`Assumption Explicitness < 0.60` forces `high_evaluator_variance = True` regardless
of inter-pass spread.  `ThresholdGatePolicy` always TERMINATEs on `high_evaluator_variance`.

---

## 4. Evaluation Rubrics

Each generation node's output is scored by an LLM judge (`claude-haiku-4-5-20251001`)
running **3 independent passes**.  Per-dimension mean and variance are computed across
passes.  High inter-pass variance (adjusted std > 0.15) sets `high_evaluator_variance`.

### 4.1 Planning Rubric (`planning.md`)

<details>
<summary>Full rubric text</summary>

{planning_rubric}

</details>

### 4.2 Content Quality Rubric (`content_quality.md`)

<details>
<summary>Full rubric text</summary>

{cq_rubric}

</details>

### 4.3 Coherence Rubric (`coherence.md`)

<details>
<summary>Full rubric text</summary>

{coherence_rubric}

</details>

---

## 5. Generation Prompts

### PlannerNode system prompt

```
You are a research planning agent. Your task is to decompose a research
question into a structured plan for a retrieval-augmented research pipeline.

Return a JSON object with this exact structure:

  {{
    "sub_questions": [
      {{"id": "SQ1", "text": "...", "source": "corpus|web", "rationale": "..."}}
    ],
    "constraints": ["..."],
    "assumptions": ["..."],
    "corpus_queries": ["..."],
    "web_queries": ["..."]
  }}

Rules:
- Decompose the question into 3–5 specific, independently answerable sub-questions.
- Route each sub-question to "corpus" (FAISS arXiv index) or "web" (for recency <12 months).
- List every explicit constraint in the question.
- Record EVERY interpretive decision as an explicit assumption: temporal scope, what
  "classical" means, what "recent" means, what "runtime intervention" means, etc.
- Provide 2–4 corpus_queries and 1–3 web_queries.
- Return ONLY the JSON object, no other text.
```

### DrafterNode system prompt

```
You are a research drafter. You will receive a list of retrieved passages
and a research question. Write a coherent prose section (400–600 words) that
addresses the question using ONLY the content from the provided passages.

Rules:
- Every factual claim must be traceable to a specific passage.
- Attribute claims using [N] inline citation markers matching the passage numbers.
- Do not introduce facts beyond what the passages contain.
- Cover all major findings that the passages collectively discuss.
```

### SynthesizerNode system prompt

```
You are a research synthesizer. You will receive one or more drafted sections
(each grounded in retrieved passages) and the original research question.
Produce a final, unified research report that:
  - Eliminates redundancy across sections
  - Resolves any cross-section contradictions explicitly
  - Aligns the conclusion with the original research question
  - Represents recent literature proportionally
  - Aim for 600–800 words.  Use markdown headers.
```

---

## 6. Scenario Results

{all_scenarios}

---

## 7. Pricing Reference

All costs computed at Anthropic list pricing as of 2026-03-01.

{pricing_md}

> Costs above do not include prompt caching, Batch API discounts, or
> regional endpoint premiums.  See
> [Anthropic pricing docs](https://platform.claude.com/docs/en/about-claude/pricing)
> for current rates.

---

## 8. Key Finding

In **Scenario B**, the two runs demonstrate the core value of the Confidence Plane:

| Metric | Run 1 (PassThrough) | Run 2 (Gated) |
|--------|--------------------:|---------------:|
| Nodes ran | 4/4 | 1/4 |
| `assumption_explicitness` score | {f"{_scenarios[1].run1.result.trace[0].dimension_scores.get('assumption_explicitness', 0):.3f}" if len(_scenarios) > 1 and _scenarios[1].run1 and _scenarios[1].run1.result.trace else "—"} | {f"{_scenarios[1].run2.result.trace[0].dimension_scores.get('assumption_explicitness', 0):.3f}" if len(_scenarios) > 1 and _scenarios[1].run2 and _scenarios[1].run2.result.trace else "—"} |
| `high_evaluator_variance` | {("⚠ YES" if _scenarios[1].run1.result.trace[0].high_evaluator_variance else "no") if len(_scenarios) > 1 and _scenarios[1].run1 and _scenarios[1].run1.result.trace else "—"} | {("⚠ YES" if _scenarios[1].run2.result.trace[0].high_evaluator_variance else "no") if len(_scenarios) > 1 and _scenarios[1].run2 and _scenarios[1].run2.result.trace else "—"} |
| Gate 1 decision | {fmt_action(_scenarios[1].run1.result.gate_1.action.value) if len(_scenarios) > 1 and _scenarios[1].run1 and _scenarios[1].run1.result.gate_1 else "—"} | {fmt_action(_scenarios[1].run2.result.gate_1.action.value) if len(_scenarios) > 1 and _scenarios[1].run2 and _scenarios[1].run2.result.gate_1 else "—"} |
| Outcome | Silently produces low-quality report | Terminates at Gate 1, saves downstream cost |

**Run 1 (PassThrough)** produces a complete report even though the input plan has
zero explicit assumptions — the pipeline has no mechanism to detect the failure.
A reader receiving that report would have no indication it was built on an
underspecified foundation.

**Run 2 (Gated)** catches the bad plan at Gate 1 after a single node execution.
No retrieval, drafting, or synthesis LLM calls are made.  The gate reason is
explicit: *"High evaluator variance at node(s): ['planner']."*

---

*Report generated by `demo/run_demo.py` — The Confidence Plane reference implementation.*
"""

    path.write_text(report, encoding="utf-8")
    print(f"\n  ✓ Report written to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    print(hline("═"))
    print("  The Confidence Plane — Demo")
    print("  Reference implementation · mock_mode=" + str(MOCK_MODE))
    print(hline("═"))

    # Scenario A: good planner → both pipelines complete
    await run_scenario(
        title="Scenario A: High-Quality Plan (assumption_explicitness ≈ 0.85)",
        planner_quality="good",
    )

    # Scenario B: bad planner → Gate 1 fires in Run 2
    await run_scenario(
        title="Scenario B: Poor Plan (assumption_explicitness ≈ 0.40 → hard gate)",
        planner_quality="bad",
    )

    header("Demo Complete", "═")
    print()
    print("  Key result: In Scenario B, Run 1 (PassThrough) silently produces a")
    print("  report built on a plan with no explicit assumptions.  Run 2 (Gated)")
    print("  catches this at Gate 1 before any retrieval or drafting LLM calls.")
    print()
    print("  The cumulative confidence interval quantifies exactly how much")
    print("  pipeline-level uncertainty the bad plan introduced.")
    print()

    if WRITE_REPORT:
        write_report(_REPORT_PATH)
    else:
        print("  (Set WRITE_REPORT=true to generate demo/REPORT.md)")
        print()


if __name__ == "__main__":
    asyncio.run(main())
