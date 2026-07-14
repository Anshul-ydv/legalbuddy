"""Bonus: semantic search over extracted clauses using embeddings.

Builds a small in-memory vector index from the extracted clauses and lets you
query it in natural language (e.g. "how can this contract be terminated?").
Uses sentence-transformers (open-source, runs locally, no API key).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ClauseRecord:
    contract_id: str
    clause_type: str
    text: str


class ClauseSearchIndex:
    """A tiny cosine-similarity search index over clause texts."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.records: list[ClauseRecord] = []
        self._embeddings = None  # numpy array [n, dim]

    def build(self, results: list[dict]) -> None:
        """Index all non-empty clauses from pipeline results."""
        records: list[ClauseRecord] = []
        for row in results:
            cid = row.get("contract_id", "")
            for clause_type in ("termination_clause", "confidentiality_clause", "liability_clause"):
                text = (row.get(clause_type) or "").strip()
                if text and text.lower() != "not specified":
                    records.append(ClauseRecord(cid, clause_type, text))

        if not records:
            logger.warning("No clauses to index.")
            self.records = []
            self._embeddings = None
            return

        self.records = records
        texts = [r.text for r in records]
        self._embeddings = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        logger.info("Indexed %d clauses.", len(records))

    def search(self, query: str, top_k: int = 5) -> list[tuple[float, ClauseRecord]]:
        """Return the top_k most semantically similar clauses to the query."""
        import numpy as np

        if self._embeddings is None or not self.records:
            return []

        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        # Cosine similarity == dot product for normalized vectors.
        scores = (self._embeddings @ q.T).ravel()
        top_idx = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.records[i]) for i in top_idx]

    @classmethod
    def from_results_file(cls, path: str | Path, model_name: str = "all-MiniLM-L6-v2") -> "ClauseSearchIndex":
        """Build an index directly from a saved results.json file."""
        with open(path, "r", encoding="utf-8") as f:
            results = json.load(f)
        index = cls(model_name)
        index.build(results)
        return index
