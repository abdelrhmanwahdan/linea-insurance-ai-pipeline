"""
Failure Pattern Store
=====================
Persists learned failure patterns and supports similarity search against
future documents to pre-emptively flag documents that match known failure modes.

Two storage tiers:
1. Structured store (in-memory dict, or PostgreSQL/MongoDB in production)
   For exact-match queries: "have we seen this exact rule violation before?"

2. Vector store (in-memory cosine sim, or Pinecone/pgvector in production)
   For fuzzy matching: "does this document look like a previous failure?"

The vector search allows the system to catch NEW variants of OLD failure patterns
before they reach the multi-agent pipeline — reducing adversarial review load.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from src.agents.schemas import FailurePattern


class FailurePatternStore:
    """
    Stores failure patterns and supports similarity-based retrieval.

    Parameters
    ----------
    similarity_threshold : Minimum cosine similarity to consider two patterns "similar"
    """

    def __init__(self, similarity_threshold: float = 0.85) -> None:
        self.threshold = similarity_threshold
        self._patterns: Dict[str, FailurePattern] = {}  # pattern_id → pattern

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert(self, pattern: FailurePattern) -> None:
        """
        Add a new pattern or increment occurrence count if an identical
        pattern_type already exists.
        """
        # Check for existing pattern of the same type
        existing = self.find_by_type(pattern.pattern_type)
        if existing:
            existing.occurrence_count += 1
            existing.last_seen = pattern.last_seen
            # Keep the more detailed detection signature
            existing.detection_signature.update(pattern.detection_signature)
        else:
            self._patterns[pattern.pattern_id] = pattern

    def remove(self, pattern_id: str) -> bool:
        """Remove a pattern by ID. Returns True if found and removed."""
        return self._patterns.pop(pattern_id, None) is not None

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def find_by_type(self, pattern_type: str) -> Optional[FailurePattern]:
        """Find an existing pattern by type (exact match)."""
        return next(
            (p for p in self._patterns.values() if p.pattern_type == pattern_type),
            None,
        )

    def find_similar(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[Tuple[FailurePattern, float]]:
        """
        Find the top_k most similar patterns using cosine similarity.

        Parameters
        ----------
        query_embedding : Vector embedding of the query document/event
        top_k           : Number of results to return

        Returns
        -------
        List of (FailurePattern, similarity_score) sorted by score descending.
        """
        if not self._patterns:
            return []

        results = []
        for pattern in self._patterns.values():
            if not pattern.embedding:
                continue
            sim = self._cosine_similarity(query_embedding, pattern.embedding)
            if sim >= self.threshold:
                results.append((pattern, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def check_document_against_patterns(
        self,
        document_embedding: List[float],
    ) -> Optional[FailurePattern]:
        """
        Check if a document matches any known failure pattern.
        Returns the most similar pattern if similarity exceeds the threshold.

        This is called BEFORE the adjudicator to pre-emptively flag documents
        that match known failure modes — bypassing the full agent pipeline.
        """
        similar = self.find_similar(document_embedding, top_k=1)
        if similar:
            pattern, score = similar[0]
            return pattern
        return None

    def all_patterns(self) -> List[FailurePattern]:
        """Return all stored patterns sorted by occurrence count (most common first)."""
        return sorted(
            self._patterns.values(),
            key=lambda p: p.occurrence_count,
            reverse=True,
        )

    def stats(self) -> Dict[str, Any]:
        """Return statistics about the pattern store."""
        patterns = list(self._patterns.values())
        if not patterns:
            return {"total_patterns": 0, "total_occurrences": 0, "types": {}}

        type_counts: Dict[str, int] = {}
        for p in patterns:
            type_counts[p.pattern_type] = type_counts.get(p.pattern_type, 0) + p.occurrence_count

        return {
            "total_patterns": len(patterns),
            "total_occurrences": sum(p.occurrence_count for p in patterns),
            "types": type_counts,
            "most_common_type": max(type_counts, key=type_counts.get),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
