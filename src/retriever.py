"""FAISS retriever for paper chunks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .index_builder import INDEX_FILE, METADATA_FILE, embed_texts
from .utils import VECTORSTORE_DIR


SearchResult = dict[str, Any]


class PaperRetriever:
    """Load a local FAISS index and retrieve paper chunks."""

    def __init__(self, vectorstore_dir: str | Path = VECTORSTORE_DIR):
        self.vectorstore_dir = Path(vectorstore_dir)
        index_path = self.vectorstore_dir / INDEX_FILE
        metadata_path = self.vectorstore_dir / METADATA_FILE

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Vectorstore artifacts are missing. Build the index first with "
                "`python -m src.index_builder`."
            )

        self.index = faiss.read_index(str(index_path))
        self.metadata: list[dict[str, Any]] = json.loads(metadata_path.read_text(encoding="utf-8"))

    def search(self, query: str, top_k: int = 6) -> list[SearchResult]:
        """Retrieve the top-k most relevant chunks for a query."""
        query_vec = embed_texts([query])
        scores, indices = self.index.search(query_vec, top_k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.metadata[int(idx)].copy()
            item["score"] = float(score)
            results.append(item)
        return results

    def search_diverse(
        self,
        query: str,
        top_k: int = 8,
        per_paper_limit: int = 2,
        fetch_k: int | None = None,
    ) -> list[SearchResult]:
        """Retrieve relevant chunks while encouraging multiple papers."""
        fetch = fetch_k or max(top_k * 4, top_k)
        candidates = self.search(query, top_k=fetch)
        counts: dict[str, int] = {}
        selected: list[SearchResult] = []

        for candidate in candidates:
            paper_id = candidate["paper_id"]
            if counts.get(paper_id, 0) >= per_paper_limit:
                continue
            selected.append(candidate)
            counts[paper_id] = counts.get(paper_id, 0) + 1
            if len(selected) >= top_k:
                break

        return selected

    def paper_count(self) -> int:
        """Return the number of unique papers represented in the metadata."""
        return len({item["paper_id"] for item in self.metadata})


def scores_to_array(results: list[SearchResult]) -> np.ndarray:
    """Convenience helper for evidence heuristics."""
    return np.array([item.get("score", 0.0) for item in results], dtype="float32")
