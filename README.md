# The Confidence Plane

**Reference implementation** of *"The Confidence Plane: Principled Uncertainty
Accounting for Multi-Agent AI Systems"*.

---

## Overview

The Confidence Plane is an **async control plane** that sits alongside a
multi-agent LLM pipeline and tracks cumulative confidence distributions
across every node in the computation graph — without blocking node execution
except at explicit **confidence gates**.

```
question
   │
PlannerNode ──┐
              │ submit_record()          ┌──────────────────────┐
RetrievalNode─┤──────────────────────── │   ConfidencePlane    │
              │ (non-blocking)           │                      │
DrafterNode ──┤                          │  RunConfidenceState  │
              │                          │  • records[]         │
SynthesizerNode                          │  • cumulative_mean   │
              │                          │  • cumulative_var    │
              │                          │  • confidence_interval│
              └─── query_gate() ──────── │  • adjust_for_corr() │
                   (flushes queue,       └──────────────────────┘
                   synchronous)
```

### Key properties

| Property | Mechanism |
|---|---|
| Non-blocking emission | Unbounded `asyncio.Queue`; `submit_record()` returns immediately |
| Synchronous gates | `asyncio.Queue.join()` flushes all pending records before policy evaluation — no `sleep()` |
| Compositional uncertainty | Cumulative mean = ∏cᵢ (paper §3.3 eq.5); variance via delta method (eq.6) |
| Source-reliability adjustment | `adjusted_var = σ² / source_reliability` (eq.4); corpus=1.0, web=0.7 |
| Hard gates | Per-rubric threshold on a specific dimension forces `high_evaluator_variance=True` |
| LLM-judge evaluator | 3-pass consensus; inter-pass variance → `high_evaluator_variance` flag |

---

## Quick start

### Prerequisites

- Python 3.12 (via pyenv or system)
- Intel Mac: torch 2.2.x is the ceiling; `sentence-transformers<3` required

```bash
git clone https://github.com/your-org/confidence-plane
cd confidence-plane

python3.12 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]" --no-deps
pip install pytest pytest-asyncio pytest-cov semantic-kernel
pip install "numpy<2" "sentence-transformers>=2.0,<3.0" faiss-cpu torch==2.2.2

cp .env.example .env
# edit .env — only ANTHROPIC_API_KEY is required for non-mock mode
```

### Run tests

```bash
python -m pytest
# 161 passed
```

### Run demo (mock mode — no API keys needed)

```bash
python -m demo.run_demo
```

### Run demo (real mode — requires ANTHROPIC_API_KEY)

```bash
MOCK_MODE=false python -m demo.run_demo
```

### Build the arXiv FAISS index (one-time)

```bash
python demo/data/fetch_abstracts.py   # ~262 papers, rate-limited
python demo/data/build_index.py       # ~13 seconds on CPU
```

---

## Architecture

### Layer 1 — Core package (`confidence_plane/`)

```
confidence_plane/
├── records.py       # DimensionScore, ConfidenceRecord, RunConfidenceState
├── policies.py      # GatePolicy, PassThroughPolicy, ThresholdGatePolicy
├── collector.py     # ConfidencePlane (async collector + gate evaluator)
├── evaluator.py     # RubricEvaluator (LLM-judge, 3-pass, hard gates)
└── adapters/
    └── semantic_kernel.py   # confidence_tracked decorator, ConfidenceGatePlugin
```

#### `ConfidenceRecord` math (§3.2)

```python
# Weighted composite mean (eq.2)
composite_mean = Σ(wᵢ · μᵢ) / Σwᵢ

# Source-reliability-adjusted variance (eq.3–4)
adjusted_varᵢ  = σᵢ² / source_reliabilityᵢ
composite_var  = Σ(wᵢ² · adjusted_varᵢ) / (Σwᵢ)²

# High evaluator variance flag
high_evaluator_variance = any(√adjusted_varᵢ > 0.15)
```

#### `RunConfidenceState` math (§3.3)

```python
cumulative_mean     = ∏ cᵢ                          # eq.5
cumulative_variance = (∏μᵢ)² × Σ(σᵢ²/μᵢ²)          # eq.6 (delta method)
confidence_interval = (mean ± 1.96·std)  clamped [0,1]

# First-order correlation correction (§3.4 eq.7)
adjusted = cumulative_mean - Σ_{i<j} ρᵢⱼ · √(pᵢ(1-pᵢ)·pⱼ(1-pⱼ))
```

#### Gate policies

| Policy | Behaviour |
|---|---|
| `PassThroughPolicy` | Always PROCEED — Run 1 baseline |
| `ThresholdGatePolicy` | ≥ proceed_threshold → PROCEED; ≥ recover_threshold → RECOVER; else TERMINATE; `high_evaluator_variance` → TERMINATE regardless |

#### `confidence_tracked` decorator

```python
from confidence_plane.adapters.semantic_kernel import confidence_tracked

evaluator = RubricEvaluator("demo/rubrics/planning.md", "planner", mock_mode=True)

@confidence_tracked("planner", plane, evaluator.evaluate)
async def my_node(input_text: str) -> dict:
    ...

# run_id is keyword-only, stripped before calling my_node
result = await my_node(input_text, run_id="run-1")
```

The decorator:
1. Calls the underlying function (without `run_id`)
2. Calls the evaluator: `record = await evaluator(output, run_id)`
3. Stamps `record.node_id` and `record.run_id`
4. Submits to the plane: `await plane.submit_record(record)`
5. Awaits processing: `await plane.await_record_processed(record)`
6. Returns the original output unchanged

### Layer 2 — Semantic Kernel adapter

`ConfidenceGatePlugin` exposes `check_gate()` as a `@kernel_function` returning
JSON — compatible with SK's native plugin system.

```python
from confidence_plane.adapters.semantic_kernel import ConfidenceGatePlugin
from confidence_plane import ThresholdGatePolicy

plugin = ConfidenceGatePlugin(plane, {
    "query_interpreter_gate": ThresholdGatePolicy(0.75, 0.50),
})
kernel.add_plugin(plugin, "confidence_gate")
```

### Layer 3 — Demo pipeline (`demo/`)

```
demo/
├── nodes/
│   ├── planner.py      # PlannerNode    — planning.md rubric
│   ├── retrieval.py    # RetrievalNode  — FAISS + heuristic evaluator
│   ├── drafter.py      # DrafterNode    — content_quality.md rubric
│   └── synthesizer.py  # SynthesizerNode — coherence.md rubric
├── rubrics/
│   ├── planning.md         # 4 dims + assumption_explicitness hard gate
│   ├── content_quality.md  # 3 dims (Factual Accuracy, Coverage, Source Fidelity)
│   └── coherence.md        # 3 dims (Cross-Section, Question Alignment, Recency)
├── data/
│   ├── fetch_abstracts.py  # arXiv API fetcher (~262 papers)
│   ├── build_index.py      # FAISS IndexFlatIP builder
│   ├── arxiv_abstracts.jsonl
│   ├── index.faiss         # 262 × 384 cosine-normalised vectors
│   ├── metadata.json
│   └── calibration/
│       ├── good_plans.json  # 5 known-good planning outputs
│       └── bad_plans.json   # 5 known-bad planning outputs
├── pipeline.py     # ResearchPipeline orchestrator + gate wiring
└── run_demo.py     # Staged comparison: Run 1 vs Run 2
```

---

## Demo scenarios

### Scenario A — High-quality plan

All four nodes score ~0.80–0.85.  Cumulative ≈ 0.41 (product formula).

```
Run 1 (PassThrough)    Run 2 (Gated, proceed=0.75/0.30)
Gate 1: PROCEED        Gate 1: PROCEED  (planner=0.845 > 0.75)
Gate 2: PROCEED        Gate 2: PROCEED  (cumulative=0.410 > 0.30)
Nodes: 4/4             Nodes: 4/4
Report: produced       Report: produced
```

### Scenario B — Bad plan (no explicit assumptions)

The planner produces a plan with an empty assumptions list.
`RubricEvaluator` scores `assumption_explicitness ≈ 0.40 < 0.60` → hard gate →
`high_evaluator_variance = True`.

```
Run 1 (PassThrough)    Run 2 (Gated)
Gate 1: PROCEED        Gate 1: TERMINATE  ← high_evaluator_variance
Gate 2: PROCEED        Gate 2: (not reached)
Nodes: 4/4             Nodes: 1/4
Report: produced       Report: not produced
CI 95%: (0.20, 0.25)  ← pipeline-level uncertainty propagated
```

**Run 1 silently delivers a report built on an untrustworthy plan.**
**Run 2 catches it before any retrieval or drafting LLM calls are made.**

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required for non-mock LLM calls |
| `MOCK_MODE` | `true` | `true` → no API calls; synthetic evaluator scores |
| `BRAVE_SEARCH_API_KEY` | — | Optional; for real web retrieval |
| `TAVILY_API_KEY` | — | Optional; alternative web search |
| `WEB_SEARCH_PROVIDER` | `brave` | `brave` or `tavily` |
| `DEMO_SEED` | `42` | RNG seed for reproducible mock scores |

---

## Tests

```
tests/
├── test_records.py    47 tests — math properties (eqs 2–7)
├── test_collector.py  19 tests — async correctness, flush guarantees
├── test_policies.py   17 tests — gate action tiers, high-var override
├── test_sk_adapter.py 29 tests — decorator, ConfidenceGatePlugin
└── test_evaluator.py  49 tests — rubric parsing, hard gates, 3-pass consensus
```

```bash
python -m pytest          # 161 passed
python -m pytest --cov=confidence_plane --cov-report=term-missing
```

---

## Paper equations reference

| Equation | Location | Implementation |
|---|---|---|
| Composite mean (eq.2) | `records.py:compute_composite()` | `Σ(wᵢμᵢ)/Σwᵢ` |
| Composite variance (eq.3) | `records.py:compute_composite()` | `Σ(wᵢ²·adj_var)/( Σwᵢ)²` |
| Source-reliability (eq.4) | `records.py:compute_composite()` | `adj_var = σ²/reliability` |
| Cumulative mean (eq.5) | `records.py:cumulative_mean` | `∏cᵢ` |
| Cumulative variance (eq.6) | `records.py:cumulative_variance` | Delta method |
| Correlation correction (eq.7) | `records.py:adjust_for_correlation()` | First-order |
