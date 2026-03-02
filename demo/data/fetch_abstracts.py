#!/usr/bin/env python3
"""
demo/data/fetch_abstracts.py
=============================
Fetch ~200 arXiv abstracts from the arXiv API and write them to
demo/data/arxiv_abstracts.jsonl.

Usage:
    python demo/data/fetch_abstracts.py

Output:
    demo/data/arxiv_abstracts.jsonl   — one JSON object per line

The output file is committed to the repository as the curated dataset.
Run demo/data/build_index.py afterwards to build the FAISS index.

Rate limiting
-------------
The arXiv API terms request at least 3 seconds between calls.
This script sleeps RATE_LIMIT_SECS between each query.

Topic clusters (per paper spec §A.1)
--------------------------------------
The queries below target six clusters relevant to the demo:
  1. LLM uncertainty quantification (semantic entropy, calibration)
  2. Multi-agent LLM systems and orchestration
  3. LLM evaluation methodology (LLM-as-judge, rubrics)
  4. Agentic systems and planning
  5. RAG and retrieval systems
  6. Error propagation and measurement theory applied to ML
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OUT_PATH        = pathlib.Path(__file__).parent / "arxiv_abstracts.jsonl"
RATE_LIMIT_SECS = 4        # arXiv asks for ≥ 3 s; we use 4 to be polite
API_BASE        = "http://export.arxiv.org/api/query"
ATOM_NS         = "http://www.w3.org/2005/Atom"

# Each entry: (search_query_string, max_results)
# The arXiv query syntax: abs:word  ti:word  cat:cs.AI  AND  OR  ANDNOT  "phrase"
# urllib.parse.urlencode encodes spaces as +, which the arXiv server accepts.
QUERIES: list[tuple[str, int]] = [
    # --- Cluster 1: LLM uncertainty quantification ---
    ('abs:"uncertainty" AND abs:"language model" AND cat:cs.AI', 30),
    ('abs:"semantic entropy"', 20),
    ('abs:"calibration" AND abs:"language model" AND abs:"uncertainty"', 25),
    ('abs:"conformal prediction" AND abs:"language model"', 15),

    # --- Cluster 2: Multi-agent LLM systems ---
    ('abs:"multi-agent" AND abs:"language model"', 25),
    ('abs:"agent" AND abs:"language model" AND abs:"orchestration"', 15),

    # --- Cluster 3: LLM evaluation methodology ---
    ('abs:"LLM-as-judge"', 20),
    ('abs:"rubric" AND abs:"language model" AND abs:"evaluation"', 15),

    # --- Cluster 4: Agentic systems and planning ---
    ('abs:"agentic" AND abs:"language model"', 20),
    ('abs:"chain-of-thought" AND abs:"uncertainty"', 15),

    # --- Cluster 5: RAG and retrieval ---
    ('abs:"retrieval-augmented generation"', 25),

    # --- Cluster 6: Error propagation and measurement theory ---
    ('abs:"error propagation" AND abs:"neural"', 15),
    ('abs:"uncertainty propagation" AND abs:"deep learning"', 15),
    ('abs:"confidence" AND abs:"chain" AND abs:"language model"', 20),
]


# ---------------------------------------------------------------------------
# Fetch and parse
# ---------------------------------------------------------------------------

def fetch_query(search_query: str, max_results: int) -> str:
    """Fetch one arXiv API query and return the raw XML response."""
    params = {
        "search_query": search_query,
        "start":        0,
        "max_results":  max_results,
        "sortBy":       "relevance",
        "sortOrder":    "descending",
    }
    url = API_BASE + "?" + urllib.parse.urlencode(params)
    print(f"  GET {url[:100]}{'…' if len(url) > 100 else ''}", flush=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "confidence-plane-demo/0.1 (research; mailto:demo@example.com)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def parse_entries(xml_text: str) -> list[dict]:
    """Parse arXiv Atom XML and return a list of abstract dicts."""
    root  = ET.fromstring(xml_text)
    ns    = {"a": ATOM_NS}
    results = []

    for entry in root.findall("a:entry", ns):
        id_url = entry.findtext("a:id", default="", namespaces=ns)
        if not id_url:
            continue

        # Extract bare arxiv ID, strip version suffix (e.g. "2412.01033v1" → "2412.01033")
        arxiv_id = re.sub(r"v\d+$", "", id_url.split("/abs/")[-1])

        title    = (entry.findtext("a:title",   default="", namespaces=ns) or "").strip()
        abstract = (entry.findtext("a:summary", default="", namespaces=ns) or "").strip()

        # Normalise whitespace (abstracts often have hard-wrapped lines)
        title    = " ".join(title.split())
        abstract = " ".join(abstract.split())

        categories = [
            c.get("term", "")
            for c in entry.findall("a:category", ns)
            if c.get("term", "").startswith("cs.")   # keep only CS categories
        ]

        if arxiv_id and title and abstract:
            results.append({
                "id":         arxiv_id,
                "title":      title,
                "abstract":   abstract,
                "categories": categories,
            })

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    seen_ids: set[str]      = set()
    all_papers: list[dict]  = []

    print(f"Fetching arXiv abstracts ({len(QUERIES)} queries)…\n")

    for i, (query, max_results) in enumerate(QUERIES, 1):
        print(f"Query {i}/{len(QUERIES)}: {query[:70]}{'…' if len(query)>70 else ''}")
        try:
            xml_text = fetch_query(query, max_results)
            entries  = parse_entries(xml_text)
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
            entries = []

        new_count = 0
        for paper in entries:
            if paper["id"] not in seen_ids:
                seen_ids.add(paper["id"])
                all_papers.append(paper)
                new_count += 1

        print(f"  → {len(entries)} returned, {new_count} new "
              f"(total unique: {len(all_papers)})")

        if i < len(QUERIES):
            time.sleep(RATE_LIMIT_SECS)

    # Write output
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for paper in all_papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(all_papers)} abstracts to {OUT_PATH}")


if __name__ == "__main__":
    main()
