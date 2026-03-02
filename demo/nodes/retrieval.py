"""
demo/nodes/retrieval.py
=======================
RetrievalNode — Corpus + web retrieval stage.

Takes the structured plan produced by PlannerNode and retrieves relevant
passages.  Two retrieval paths:

  corpus  — FAISS IndexFlatIP over 262 arXiv abstracts (inner product on
             L2-normalised vectors = cosine similarity).
  web     — Mock only in the demo (web queries are logged but not executed;
             set TAVILY_API_KEY or BRAVE_SEARCH_API_KEY + MOCK_MODE=false to
             enable real web retrieval).

Confidence tracking
-------------------
Methodology: HEURISTIC (not LLM_JUDGE — retrieval quality is measured by
cosine similarity scores, not by a rubric).
Two dimensions:
  coverage  — fraction of sub-questions with at least one passage above the
               relevance threshold (default 0.50).
  relevance — mean cosine similarity across all returned passages.
Both dimensions have equal weight (0.50) and source_reliability=1.0 (the
similarity scores come directly from the same model used to build the index).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from confidence_plane import ConfidencePlane
from confidence_plane.adapters.semantic_kernel import confidence_tracked
from confidence_plane.records import (
    ConfidenceRecord,
    DimensionScore,
    EvalMethodology,
)

log = logging.getLogger(__name__)

_DEMO_DIR = Path(__file__).parent.parent
_INDEX_PATH = _DEMO_DIR / "data" / "index.faiss"
_META_PATH  = _DEMO_DIR / "data" / "metadata.json"
_MODEL_NAME = "all-MiniLM-L6-v2"
_TOP_K      = 5
_REL_THRESH = 0.50   # cosine similarity threshold for "covered" sub-question


# ---------------------------------------------------------------------------
# Heuristic evaluator
# ---------------------------------------------------------------------------

async def _eval_retrieval(output: dict[str, Any], run_id: str) -> ConfidenceRecord:
    """
    Heuristic evaluator for retrieval quality.

    ``output`` is the dict returned by RetrievalNode._do_run:
        {
            "passages": [
                {"id": ..., "title": ..., "abstract": ...,
                 "source": "corpus|web", "score": float}
            ],
            "sub_question_coverage": {"SQ1": bool, "SQ2": bool, ...},
        }

    Dimensions:
      coverage  (0.50)  — fraction of sub-questions with score > _REL_THRESH
      relevance (0.50)  — mean cosine similarity of all passages
    """
    passages = output.get("passages", [])
    sqc      = output.get("sub_question_coverage", {})

    scores = [float(p["score"]) for p in passages]

    # coverage: fraction of sub-questions that got a relevant passage
    n_sq    = len(sqc) or 1
    cov_val = sum(1 for v in sqc.values() if v) / n_sq

    # relevance: mean cosine similarity across all passages
    rel_val = (sum(scores) / len(scores)) if scores else 0.0

    ds_cov = DimensionScore(
        dimension="coverage",
        mean=float(cov_val),
        variance=0.0,           # heuristic scores have no inter-pass spread
        weight=0.50,
        methodology=EvalMethodology.EMBEDDING_SIM,
        source_reliability=1.0,
    )
    ds_rel = DimensionScore(
        dimension="relevance",
        mean=float(rel_val),
        variance=0.0,
        weight=0.50,
        methodology=EvalMethodology.EMBEDDING_SIM,
        source_reliability=1.0,
    )

    record = ConfidenceRecord(
        node_id="__pending__",
        run_id="__pending__",
        methodology=EvalMethodology.EMBEDDING_SIM,
        dimension_scores=[ds_cov, ds_rel],
        eval_pass_count=1,
        rubric_version="retrieval_heuristic",
    )
    record.compute_composite()
    return record


# ---------------------------------------------------------------------------
# Mock retrieval output
# ---------------------------------------------------------------------------

def _load_mock_passages(n: int = 6) -> list[dict[str, Any]]:
    """
    Return the first n entries from metadata.json with synthetic scores.
    Falls back to hardcoded stubs if the index hasn't been built yet.
    """
    if _META_PATH.exists():
        with _META_PATH.open(encoding="utf-8") as f:
            meta = json.load(f)
        import random
        results = []
        for entry in meta[:n]:
            results.append({
                "id":       entry.get("id", "unknown"),
                "title":    entry.get("title", ""),
                "abstract": entry.get("abstract", "")[:400],
                "source":   "corpus",
                "score":    round(random.uniform(0.60, 0.90), 4),
            })
        return results

    # Fallback stubs
    return [
        {
            "id": "2402.stub1",
            "title": "Uncertainty Propagation in LLM Agent Pipelines",
            "abstract": "We present a theoretical framework for uncertainty propagation in multi-step LLM reasoning chains, drawing on classical delta-method error propagation and extending it to discrete, high-dimensional token distributions.",
            "source": "corpus",
            "score": 0.82,
        },
        {
            "id": "2403.stub2",
            "title": "Calibrated Confidence for LLM-Based Decision Systems",
            "abstract": "Existing confidence calibration techniques for single LLM inferences do not generalise to multi-agent pipelines. We propose a runtime scoring approach that maintains calibrated uncertainty across agent hand-offs.",
            "source": "corpus",
            "score": 0.76,
        },
        {
            "id": "2401.stub3",
            "title": "On the Delta Method for Neural Network Uncertainty",
            "abstract": "We revisit the delta method — a first-order Taylor approximation from classical statistics — and derive conditions under which it provides a useful bound on uncertainty in deep learning outputs.",
            "source": "corpus",
            "score": 0.71,
        },
    ]


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class RetrievalNode:
    """
    Corpus and web retrieval node.

    Parameters
    ----------
    plane : ConfidencePlane
    mock_mode : bool
        If True, return passages from the first N metadata.json entries with
        synthetic similarity scores.  FAISS / sentence-transformers are not
        loaded.
    top_k : int
        Number of FAISS nearest neighbours to retrieve per query.
    relevance_threshold : float
        Cosine similarity threshold above which a passage is counted as
        "covering" a sub-question for the coverage score.
    """

    NODE_ID = "retrieval"

    def __init__(
        self,
        plane: ConfidencePlane,
        *,
        mock_mode: bool = True,
        top_k: int = _TOP_K,
        relevance_threshold: float = _REL_THRESH,
    ) -> None:
        self._plane     = plane
        self._mock_mode = mock_mode
        self._top_k     = top_k
        self._rel_thresh = relevance_threshold

        # Lazy-loaded in real mode
        self._index: Any = None
        self._meta:  list[dict[str, Any]] = []
        self._model: Any = None

        self.run = confidence_tracked(
            self.NODE_ID,
            plane,
            _eval_retrieval,
        )(self._do_run)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _do_run(self, plan: dict[str, Any]) -> dict[str, Any]:
        if self._mock_mode:
            return self._mock_retrieval(plan)
        return await self._real_retrieval(plan)

    def _mock_retrieval(self, plan: dict[str, Any]) -> dict[str, Any]:
        passages = _load_mock_passages(self._top_k + 1)
        sub_questions = plan.get("sub_questions", [])
        # Pretend each corpus sub-question is covered
        coverage = {
            sq["id"]: sq.get("source", "corpus") == "corpus"
            for sq in sub_questions
        }
        return {
            "passages": passages,
            "sub_question_coverage": coverage,
            "queries_used": plan.get("corpus_queries", []),
        }

    async def _real_retrieval(self, plan: dict[str, Any]) -> dict[str, Any]:
        """
        Embed corpus_queries, search FAISS, deduplicate, return passages.
        Runs in a thread executor to avoid blocking the event loop.
        """
        import asyncio
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._sync_retrieval, plan)

    def _sync_retrieval(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Synchronous FAISS search (called from executor)."""
        self._ensure_loaded()

        corpus_queries = plan.get("corpus_queries", [])
        sub_questions  = plan.get("sub_questions", [])

        import numpy as np
        import faiss

        # Embed all queries at once for efficiency
        all_queries = corpus_queries or ["uncertainty LLM agent"]
        embeddings = self._model.encode(
            all_queries, normalize_embeddings=True, show_progress_bar=False,
        )
        embeddings = embeddings.astype("float32")

        # Search
        seen: dict[str, dict[str, Any]] = {}
        for q_idx, vec in enumerate(embeddings):
            scores_arr, ids_arr = self._index.search(vec.reshape(1, -1), self._top_k)
            for score, idx in zip(scores_arr[0], ids_arr[0]):
                if idx < 0:
                    continue
                entry = self._meta[idx]
                pid   = entry["id"]
                if pid in seen:
                    seen[pid]["score"] = max(seen[pid]["score"], float(score))
                else:
                    seen[pid] = {
                        "id":       pid,
                        "title":    entry.get("title", ""),
                        "abstract": entry.get("abstract", "")[:600],
                        "source":   "corpus",
                        "score":    float(score),
                    }

        passages = sorted(seen.values(), key=lambda p: p["score"], reverse=True)

        # Sub-question coverage heuristic: each corpus SQ covered if any
        # passage has score > threshold
        max_score = max((p["score"] for p in passages), default=0.0)
        coverage: dict[str, bool] = {}
        for sq in sub_questions:
            if sq.get("source", "corpus") == "corpus":
                coverage[sq["id"]] = max_score >= self._rel_thresh
            else:
                # web sub-questions not covered by corpus retrieval
                coverage[sq["id"]] = False

        return {
            "passages":              passages,
            "sub_question_coverage": coverage,
            "queries_used":          corpus_queries,
        }

    def _ensure_loaded(self) -> None:
        """Lazy-load FAISS index, metadata, and sentence-transformer model."""
        if self._index is not None:
            return

        import faiss
        from sentence_transformers import SentenceTransformer

        if not _INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {_INDEX_PATH}. "
                "Run demo/data/build_index.py first."
            )
        self._index = faiss.read_index(str(_INDEX_PATH))
        with _META_PATH.open(encoding="utf-8") as f:
            self._meta = json.load(f)
        self._model = SentenceTransformer(_MODEL_NAME)
        log.info(
            "RetrievalNode: loaded FAISS index (%d vectors) + %d metadata entries",
            self._index.ntotal, len(self._meta),
        )
