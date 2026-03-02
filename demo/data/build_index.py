#!/usr/bin/env python3
"""
demo/data/build_index.py
=========================
Build a FAISS vector index from the curated arXiv abstracts.

Usage:
    python demo/data/build_index.py

Inputs:
    demo/data/arxiv_abstracts.jsonl

Outputs:
    demo/data/index.faiss      — FAISS IndexFlatIP over L2-normalised embeddings
    demo/data/metadata.json    — list of {id, title, abstract, categories}
                                 index i in metadata ↔ vector i in FAISS

Embedding model: all-MiniLM-L6-v2 (384-dim, fast, MIT-licensed)
Similarity: inner product over L2-normalised vectors = cosine similarity

Why IndexFlatIP?
----------------
IndexFlatIP performs exhaustive inner-product search.  When vectors are
L2-normalised, inner product equals cosine similarity.  For a corpus of
~200 abstracts the exhaustive search is fast enough for the demo; there
is no approximation error.  If the corpus were scaled to 10k+ entries,
an IndexIVFFlat or HNSW index would be appropriate.

Why concatenate title + abstract?
----------------------------------
Embedding title+abstract improves recall for queries that match title
terms not present in the abstract, which is common in short ML papers.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_DIR   = pathlib.Path(__file__).parent
JSONL_PATH = DATA_DIR / "arxiv_abstracts.jsonl"
INDEX_PATH = DATA_DIR / "index.faiss"
META_PATH  = DATA_DIR / "metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim; fast; sufficient for retrieval demo


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def load_abstracts(path: pathlib.Path) -> list[dict]:
    papers = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                papers.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"Skipping line {lineno}: {exc}", file=sys.stderr)
    return papers


def build_index(papers: list[dict]) -> None:
    print(f"Loaded {len(papers)} abstracts.", flush=True)

    # ---- Embed --------------------------------------------------------------
    model = SentenceTransformer(MODEL_NAME)
    # Concatenate title + abstract for richer representations.
    # A separator ". " prevents the encoder from treating them as one sentence.
    texts = [f"{p['title']}. {p['abstract']}" for p in papers]

    print(f"Embedding {len(texts)} texts with '{MODEL_NAME}'…", flush=True)
    t0 = time.perf_counter()
    embeddings: np.ndarray = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=False,   # we normalise explicitly below
    )
    elapsed = time.perf_counter() - t0
    print(f"Embedded in {elapsed:.1f}s  shape={embeddings.shape}", flush=True)

    # ---- L2-normalise for cosine similarity via IndexFlatIP ----------------
    # faiss.normalize_L2 operates in-place on float32 arrays.
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    # ---- Build index --------------------------------------------------------
    dim   = embeddings.shape[1]   # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"Built IndexFlatIP: ntotal={index.ntotal}, dim={dim}")

    # ---- Save index ---------------------------------------------------------
    faiss.write_index(index, str(INDEX_PATH))
    index_kb = INDEX_PATH.stat().st_size // 1024
    print(f"Saved index → {INDEX_PATH}  ({index_kb} KB)")

    # ---- Save metadata ------------------------------------------------------
    # Keep only the fields needed by the retrieval node.
    metadata = [
        {
            "id":         p["id"],
            "title":      p["title"],
            "abstract":   p["abstract"],
            "categories": p.get("categories", []),
        }
        for p in papers
    ]
    with META_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    meta_kb = META_PATH.stat().st_size // 1024
    print(f"Saved metadata → {META_PATH}  ({meta_kb} KB)")


def main() -> None:
    if not JSONL_PATH.exists():
        print(
            f"ERROR: {JSONL_PATH} not found.\n"
            "Run python demo/data/fetch_abstracts.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    papers = load_abstracts(JSONL_PATH)
    if not papers:
        print("ERROR: no abstracts loaded — check the JSONL file.", file=sys.stderr)
        sys.exit(1)

    build_index(papers)
    print("\nDone.  Index and metadata are ready for the retrieval node.")


if __name__ == "__main__":
    main()
