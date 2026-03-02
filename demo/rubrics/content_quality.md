# Content Quality Node Evaluation Rubric

**Version:** 1.0
**Node:** Drafter
**Methodology:** LLM_JUDGE (3-pass consensus)

---

## Purpose

This rubric evaluates the output of the Drafter node: a synthesised prose section
(or full draft report) that integrates retrieved passages into a coherent answer to
the original research question.

A high-scoring draft is one where **every factual claim is traceable to a
retrieved passage**, coverage is comprehensive without fabricating content beyond
what retrieval provided, and the source of each claim is correctly attributed.

---

## Instructions for the Evaluator

1. Read the original research question carefully.
2. Read the list of retrieved passages that were provided as context.
3. Read the draft in full before scoring any dimension.
4. Score each dimension independently on the [0.0, 1.0] scale using only
   the anchor points below. Interpolate linearly between anchors.
5. Apply the anchors strictly — do not reward writing quality or prose style,
   only factual fidelity, coverage breadth, and source attribution.
6. Return scores in the JSON format specified at the end of this document.

**Do not apply independent judgment about what constitutes good writing.**
Score only against these criteria.

---

## Dimension 1: Factual Accuracy

**Weight: 0.40**

Does every factual claim in the draft correspond to a claim made in at least one
retrieved passage? A claim is "factual" if it asserts a specific finding, method,
result, or relationship rather than a general framing statement.

| Score | Criterion |
|-------|-----------|
| **1.0** | Every factual claim in the draft is directly traceable to at least one retrieved passage. No fabricated claims, no hallucinated citations, no extrapolations beyond what was retrieved. |
| **0.7** | All major claims are grounded. One minor claim is present that is plausible but not directly traceable — it could be an unattributed inference from retrieved content. |
| **0.5** | Most claims are grounded; one factual claim is an extrapolation or paraphrase that materially overstates what the retrieved passages actually say. |
| **0.3** | Multiple claims are ungrounded or represent notable extrapolations. A reader comparing the draft to the retrieved passages would notice the divergence. |
| **0.0** | One or more claims directly contradict retrieved passages, or a significant factual section is fabricated without any grounding in the provided retrieval context. |

**Signals to look for:**
- Specific numbers, percentages, or results that do not appear in retrieved passages
- Named methods or systems presented as fact that retrieval does not mention
- Causal claims ("X causes Y") where retrieval only shows correlation
- Claims about what "recent work shows" that are absent from retrieved passages

---

## Dimension 2: Coverage

**Weight: 0.35**

Does the draft address all major sub-questions and aspects that the retrieved
passages collectively speak to? Coverage measures completeness relative to what
retrieval *made available*, not relative to the ideal answer.

| Score | Criterion |
|-------|-----------|
| **1.0** | The draft addresses every substantial topic that the retrieved passages collectively cover. No significant retrieved finding is omitted without explanation. |
| **0.7** | The draft covers the core findings well; one retrieved topic is absent or lightly treated but it is a secondary finding rather than a central one. |
| **0.5** | The draft covers the main topic but omits a substantial secondary aspect that multiple retrieved passages discuss and that a reader would expect to see addressed. |
| **0.3** | Significant retrieved content is unused; the draft covers roughly half the available material. |
| **0.0** | The draft ignores large sections of retrieved content and would leave a reader who read the passages unsatisfied with the coverage. |

**Note on over-generation:** A draft that adds material beyond retrieved passages
to fill apparent gaps should be penalised on Factual Accuracy (not Coverage).
Coverage only measures *what was available vs. what was used*.

---

## Dimension 3: Source Fidelity

**Weight: 0.25**

When the draft attributes a claim to a source (by title, author, or citation),
does the attribution match the retrieved passage it purports to cite?

| Score | Criterion |
|-------|-----------|
| **1.0** | Every attribution in the draft matches a retrieved passage. Citations are present for all specific claims that warrant them. No citation maps to the wrong paper. |
| **0.7** | All attributions are correct; one specific claim that warrants a citation is unattributed but the content is otherwise correct. |
| **0.5** | One attribution is slightly mismatched (e.g., an author or year is wrong, or the cited paper discusses a related but not the same finding). |
| **0.3** | Multiple attribution errors or omissions; a reader checking sources would find a notable discrepancy between the draft and the papers cited. |
| **0.0** | A citation is fabricated (points to a non-retrieved or non-existent source), or a major finding is attributed to the wrong paper in a way that misrepresents the literature. |

**Source reliability note:** The `source_reliability` field on each
`DimensionScore` should reflect the retrieval source used:
- Corpus (arXiv FAISS index): 1.0
- Web search result: 0.7
- Unverified web snippet: 0.5

The evaluator does not need to set `source_reliability` directly — it is set
by the Drafter node wrapper based on which source returned each passage.

---

## Output Format

Return **only** the following JSON object, with no surrounding text:

```json
{
  "dimensions": {
    "factual_accuracy": <float in [0.0, 1.0]>,
    "coverage":         <float in [0.0, 1.0]>,
    "source_fidelity":  <float in [0.0, 1.0]>
  }
}
```
