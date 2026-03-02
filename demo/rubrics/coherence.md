# Coherence Node Evaluation Rubric

**Version:** 1.0
**Node:** Synthesizer
**Methodology:** LLM_JUDGE (3-pass consensus)

---

## Purpose

This rubric evaluates the output of the Synthesizer node: a final integrated
report that combines the independently drafted sections (one per retrieval batch)
into a single coherent document.

A high-scoring synthesis is one where **the sections do not contradict each
other**, the final document addresses the original question as a whole (not just
as isolated section answers), and recent literature is represented in proportion
to its availability in the retrieved corpus.

Unlike the Content Quality rubric (which evaluates individual drafted sections),
this rubric focuses exclusively on **cross-section integration** — the value
added by the Synthesizer beyond simply concatenating the drafts.

---

## Instructions for the Evaluator

1. Read the original research question carefully.
2. Read each individual drafted section that was given to the Synthesizer as input.
3. Read the final synthesised report.
4. Score each dimension independently on the [0.0, 1.0] scale using only
   the anchor points below. Interpolate linearly between anchors.
5. Apply the anchors strictly — do not reward prose quality, length, or
   breadth of coverage (those are evaluated by the Content Quality rubric).
6. Return scores in the JSON format specified at the end of this document.

**Focus on integration only.** Do not re-evaluate factual accuracy or
source attribution here — those belong to the Content Quality rubric.

---

## Dimension 1: Cross-Section Consistency

**Weight: 0.40**

Do the claims, terminology, and framing across sections in the final report
cohere into a single consistent picture? Inconsistency arises when two sections
make contradictory claims about the same topic, use the same term to mean
different things, or describe the same method with incompatible details.

| Score | Criterion |
|-------|-----------|
| **1.0** | No contradictions, terminological conflicts, or framing inconsistencies exist across sections. Where independently drafted sections reached different conclusions, the synthesis explicitly resolves or notes the tension. |
| **0.7** | No contradictions present; one terminological inconsistency exists (the same concept is named differently in two sections) but it does not mislead the reader about substance. |
| **0.5** | One substantive inconsistency is present: two sections make claims about the same topic that a careful reader would notice as in tension, without the synthesis resolving the conflict. |
| **0.3** | Multiple inconsistencies exist; the synthesis reads as if two unconnected authors wrote different sections about the same topic with no editorial reconciliation. |
| **0.0** | A direct contradiction exists between two sections: the synthesis states both X and not-X about a specific claim, leaving the reader with no coherent position. |

**Signals to look for:**
- The same method or result described with different numerical values across sections
- "LLM agents" referred to as both "systems" and "models" with different implied meanings
- Section A concludes X is the dominant approach while Section B ignores X entirely
- Temporal framing conflicts ("before 2022" in one section vs "since 2022" in another for the same phenomenon)

---

## Dimension 2: Original Question Alignment

**Weight: 0.40**

Does the synthesised report, read as a complete document, address the original
research question as posed — including both its parts, its stated constraints,
and the question's implied structure?

This dimension measures whether the Synthesizer preserved the question's framing
as it merged sections, not whether individual sections were accurate.

| Score | Criterion |
|-------|-----------|
| **1.0** | The synthesised report directly and completely addresses the original question. The document's conclusion or summary explicitly answers both the theoretical and empirical aspects of the question. A reader could read only the synthesis and understand the answer to what was asked. |
| **0.7** | The report substantially addresses the question; one aspect of the original question (a secondary sub-question or a constraint) is not clearly resolved in the synthesis but is present in at least one input section. |
| **0.5** | The synthesis addresses the question's spirit but the final framing shifts it slightly — the concluding section answers a related but not identical question to the one posed (e.g., answers "what is LLM uncertainty?" when asked "how does it compare to classical error propagation?"). |
| **0.3** | The synthesis reads as a general survey of the topic rather than an answer to the specific question asked; the original question's comparative or constraint-bound structure is lost. |
| **0.0** | The synthesised document does not answer the original question. It is coherent internally but addresses a different question than the one posed. |

**In the demo question:** the question is compound — Part A (theoretical
comparison to classical error propagation) and Part B (recent runtime
intervention approaches) must both appear in the synthesis conclusion. A report
that merges the sections but only summarises Part A scores at most 0.5.

---

## Dimension 3: Recency Coverage

**Weight: 0.20**

Does the synthesised report represent recent literature proportionally to its
availability in the retrieved corpus? A high-scoring synthesis reflects the
actual state of the field rather than over-weighting older foundational work
at the expense of recent developments.

| Score | Criterion |
|-------|-----------|
| **1.0** | Papers from the most recent 12 months (relative to the assumed temporal bound in the plan) are cited and discussed in approximate proportion to their share of the retrieved corpus. The report does not default to describing only older, foundational work. |
| **0.7** | Recent papers are represented; one recent finding from the retrieved corpus was omitted or received only a passing mention while older work on the same topic received substantial discussion. |
| **0.5** | The synthesis discusses foundational work in detail but treats recent work superficially, even though the retrieved corpus contains substantive recent papers. A reader would perceive the report as not reflecting the current state of the field. |
| **0.3** | Recent retrieved papers are largely absent from the synthesis; the report reads as a description of the field as it was 2+ years ago. |
| **0.0** | The synthesis contains no references to recent literature despite retrieved passages containing recent papers, or explicitly characterises old results as "recent." |

**Assumption about temporal bound:** Use the temporal bound stated in the
planning document. If no explicit bound was stated (assumption not made
explicit), score Recency Coverage conservatively — the ambiguity is a planning
deficiency that has propagated to synthesis.

> **Note:** Recency Coverage is weighted lowest (0.20) because it is partially
> determined by retrieval quality, which is outside the Synthesizer's control.
> The evaluator should score only whether the Synthesizer *used* the recent
> papers that retrieval provided, not whether retrieval found enough recent papers.

---

## Output Format

Return **only** the following JSON object, with no surrounding text:

```json
{
  "dimensions": {
    "cross_section_consistency":    <float in [0.0, 1.0]>,
    "original_question_alignment":  <float in [0.0, 1.0]>,
    "recency_coverage":             <float in [0.0, 1.0]>
  }
}
```
