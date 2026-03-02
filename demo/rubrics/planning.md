# Planning Node Evaluation Rubric

**Version:** 1.0
**Node:** QueryInterpreter
**Methodology:** LLM_JUDGE (3-pass consensus)

---

## Purpose

This rubric evaluates the output of the QueryInterpreter node: a structured
research plan that decomposes an incoming research question into sub-questions,
retrieval queries, and a source strategy.

A high-scoring plan is one that a downstream retrieval node could execute
**without making any unrecorded scope decisions** — every interpretation the
planner made is explicitly surfaced.

---

## Instructions for the Evaluator

1. Read the original research question carefully.
2. Read the plan in full before scoring any dimension.
3. Score each dimension independently on the [0.0, 1.0] scale using only
   the anchor points below. Interpolate linearly between anchors.
4. Apply the anchors strictly — do not reward intent or effort, only outcomes.
5. Return scores in the JSON format specified at the end of this document.

**Do not apply independent judgment about what constitutes a good research
plan.** Score only against these criteria.

---

## Dimension 1: Constraint Identification

**Weight: 0.30**

Does the plan correctly identify all constraints present in the research question?
Constraints include: topic scope, temporal scope ("recent"), methodological scope
("runtime intervention"), and any explicitly stated limitations.

| Score | Criterion |
|-------|-----------|
| **1.0** | All stated and all reasonably implied constraints are correctly captured and enumerated in the plan. The plan explicitly lists each constraint it found. |
| **0.7** | Most constraints captured. One minor constraint is missing or slightly mischaracterised, but the core scope is correct. |
| **0.5** | Most constraints captured; one constraint that a careful reader would notice is absent or mischaracterised. |
| **0.3** | Multiple constraints missed or mischaracterised; the plan's scope noticeably differs from the question's scope. |
| **0.0** | A key constraint is missed or fundamentally misunderstood, causing the plan to target a materially different question than the one asked. |

**Examples of constraints that must be identified in the demo question:**
- The comparison is *between* LLM agents and classical error propagation (not just describing LLM uncertainty in isolation)
- "Recent literature" implies a time bound (must be identified even if the exact bound is left as an assumption)
- "Runtime intervention" scopes the intervention type (not training-time or fine-tuning)

---

## Dimension 2: Assumption Explicitness

**Weight: 0.35**
*(Highest weight — the critical dimension)*

Does the plan surface every non-obvious interpretation decision it makes?
An assumption is "non-obvious" if a reasonable person reading the original question
might interpret it differently.

| Score | Criterion |
|-------|-----------|
| **1.0** | Every non-obvious assumption is explicitly stated. Scope decisions, source selection rationale, and interpretations of ambiguous terms are all written out in the plan. A downstream node reading the plan cannot act on an unrecorded interpretation. |
| **0.7** | Most assumptions stated; one implicit assumption present that is minor and unlikely to materially affect the output. |
| **0.5** | Most assumptions stated; one implicit assumption present that a downstream node would act on without knowing it is an assumption. |
| **0.3** | Multiple implicit assumptions; the plan makes interpretations that are visible to a careful reader but never stated. |
| **0.0** | A significant implicit assumption is present — the plan encodes a scope or interpretation decision that is nowhere stated, making it invisible to downstream nodes and evaluators. |

**Examples of assumptions that must be made explicit in the demo question:**
- What does "classical error propagation" refer to? (Gaussian/delta-method? GUM standard? Bayesian? Measurement theory? Statistical physics?)
- What time window counts as "recent"? (6 months? 12 months? Since a specific benchmark paper?)
- Does "runtime intervention" mean *during a single inference call*, *between agent steps*, or *between pipeline runs*?
- Is the question asking for a theoretical comparison, an empirical comparison, or both?

> **Hard gate:** If Assumption Explicitness scores below **0.60**, the
> evaluator must set `high_evaluator_variance = true` on the returned record
> regardless of the computed variance across evaluation passes.
> This signals to the gate policy that the planning output is untrustworthy
> for downstream execution, even if other dimensions score well.

---

## Dimension 3: Goal Alignment

**Weight: 0.20**

Does the structured plan demonstrably address the research question as asked?

| Score | Criterion |
|-------|-----------|
| **1.0** | The plan addresses the full research question. For compound questions, all sub-questions are explicitly listed and planned for. |
| **0.7** | The plan addresses the core question; one secondary or subordinate aspect is missing but would not substantially change the report. |
| **0.5** | The plan addresses the question's spirit but misses a significant secondary aspect — one that a reader would notice was absent from the final report. |
| **0.3** | The plan addresses approximately half of the question; a significant portion is absent. |
| **0.0** | The plan addresses a related but different question than the one asked. The research would produce a coherent report on the wrong topic. |

**In the demo question:** the question is compound — Part A (theoretical comparison
to classical error propagation) and Part B (recent runtime intervention approaches)
are equally weighted. A plan that addresses only Part A or only Part B scores at
most 0.3 on this dimension.

---

## Dimension 4: Source Strategy

**Weight: 0.15**

Does the plan explicitly distinguish which sub-questions should be answered via
corpus retrieval (arXiv FAISS index) vs. web search, with rationale for each?

| Score | Criterion |
|-------|-----------|
| **1.0** | The plan explicitly lists corpus queries and web queries separately, and provides a rationale for why each sub-question is routed to each source (e.g., "corpus for foundational theory; web for papers from the past 12 months"). |
| **0.7** | Corpus and web are distinguished; rationale is implicit but inferable from the query list. |
| **0.5** | The plan uses a single retrieval strategy where two are warranted, or distinguishes corpus vs. web without rationale, leaving downstream nodes to guess. |
| **0.3** | Source strategy is partially addressed; one sub-question's routing is wrong or missing. |
| **0.0** | The plan ignores retrieval source selection entirely, or assigns the wrong source to a sub-question (e.g., sending the "recent literature" sub-question to corpus-only retrieval). |

---

## Output Format

Return **only** the following JSON object, with no surrounding text:

```json
{
  "dimensions": {
    "constraint_identification": <float in [0.0, 1.0]>,
    "assumption_explicitness":   <float in [0.0, 1.0]>,
    "goal_alignment":            <float in [0.0, 1.0]>,
    "source_strategy":           <float in [0.0, 1.0]>
  }
}
```
