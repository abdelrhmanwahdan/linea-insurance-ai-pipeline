"""
Workload Simulator
==================
Generates synthetic document batches with controlled difficulty distribution.

Distribution: 70% easy / 20% medium / 10% hard (mirrors real-world split).

For 1000 documents:
  - 700 easy:   U in [0.10, 0.40]  → fast rail
  - 200 medium: U in [0.40, 0.70]  → could go either way
  - 100 hard:   U in [0.70, 0.99]  → VLM consensus
"""

from __future__ import annotations

import random
from typing import Any, Dict, Iterator, List, Optional, Tuple

from src.traffic_controller.uncertainty_scorer import (
    DocumentFeatures,
    LanguageStats,
    LayoutFeatures,
    PolicyRefFeatures,
    TokenFeature,
)


# ──────────────────────────────────────────────────────────────────────────────
# Difficulty tier definitions
# ──────────────────────────────────────────────────────────────────────────────


EASY_TIER = {
    "token_confidence_range": (0.88, 0.99),
    "n_columns": 1,
    "has_stamps": False,
    "has_tables": False,
    "handwritten_ratio_range": (0.0, 0.05),
    "p_arabic_range": (0.85, 0.99),
    "p_english_range": (0.01, 0.15),
    "policy_ref_distance_range": (0.02, 0.10),
    "token_count_range": (8, 20),
}

MEDIUM_TIER = {
    "token_confidence_range": (0.55, 0.80),
    "n_columns_choices": [1, 2],
    "has_stamps_prob": 0.2,
    "has_tables_prob": 0.15,
    "handwritten_ratio_range": (0.05, 0.25),
    "p_arabic_range": (0.55, 0.85),
    "p_english_range": (0.15, 0.45),
    "policy_ref_distance_range": (0.20, 0.55),
    "token_count_range": (6, 15),
}

HARD_TIER = {
    "token_confidence_range": (0.18, 0.50),
    "n_columns": 2,
    "has_stamps": True,
    "has_tables_prob": 0.50,
    "handwritten_ratio_range": (0.25, 0.75),
    "p_arabic_range": (0.40, 0.60),
    "p_english_range": (0.35, 0.55),
    "policy_ref_missing_prob": 0.60,
    "policy_ref_distance_range": (0.65, 0.95),
    "token_count_range": (4, 12),
}


class WorkloadSimulator:
    """
    Generates batches of synthetic DocumentFeatures with controlled difficulty.

    Parameters
    ----------
    easy_fraction   : Fraction of easy docs (default 0.70)
    medium_fraction : Fraction of medium docs (default 0.20)
    hard_fraction   : Fraction of hard docs (default 0.10)
    rng_seed        : Reproducibility seed
    """

    def __init__(
        self,
        easy_fraction: float = 0.70,
        medium_fraction: float = 0.20,
        hard_fraction: float = 0.10,
        rng_seed: Optional[int] = 42,
    ) -> None:
        if abs(easy_fraction + medium_fraction + hard_fraction - 1.0) > 1e-6:
            raise ValueError("Tier fractions must sum to 1.0")
        self.easy_fraction = easy_fraction
        self.medium_fraction = medium_fraction
        self.hard_fraction = hard_fraction
        self._rng = random.Random(rng_seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, n: int = 1000) -> List[DocumentFeatures]:
        """Generate n synthetic documents with the configured difficulty split."""
        n_easy = int(n * self.easy_fraction)
        n_hard = int(n * self.hard_fraction)
        n_medium = n - n_easy - n_hard

        docs = []
        for i in range(n_easy):
            docs.append(self._make_easy(f"SIM-EASY-{i+1:05d}"))
        for i in range(n_medium):
            docs.append(self._make_medium(f"SIM-MED-{i+1:05d}"))
        for i in range(n_hard):
            docs.append(self._make_hard(f"SIM-HARD-{i+1:05d}"))

        self._rng.shuffle(docs)
        return docs

    def generate_stream(self, n: int = 1000) -> Iterator[DocumentFeatures]:
        """Yield documents one at a time (memory efficient for large n)."""
        yield from self.generate(n)

    # ------------------------------------------------------------------
    # Tier generators
    # ------------------------------------------------------------------

    def _make_easy(self, doc_id: str) -> DocumentFeatures:
        r = self._rng
        t = EASY_TIER
        n_tok = r.randint(*t["token_count_range"])
        tokens = self._make_tokens(n_tok, *t["token_confidence_range"])
        p_ar = r.uniform(*t["p_arabic_range"])
        p_en = min(1.0 - p_ar, r.uniform(*t["p_english_range"]))
        dist = r.uniform(*t["policy_ref_distance_range"])
        return DocumentFeatures(
            document_id=doc_id,
            tokens=tokens,
            layout=LayoutFeatures(
                n_columns=t["n_columns"],
                has_overlapping_stamps=t["has_stamps"],
                has_tables=t["has_tables"],
                handwritten_ratio=r.uniform(*t["handwritten_ratio_range"]),
            ),
            language=LanguageStats(p_arabic=round(p_ar, 4), p_english=round(p_en, 4)),
            policy_ref=PolicyRefFeatures(
                extracted_ref=f"POL-2024-v{r.choice(['2.8', '3.2', '3.5'])}",
                nearest_cosine_distance=round(dist, 4),
            ),
        )

    def _make_medium(self, doc_id: str) -> DocumentFeatures:
        r = self._rng
        t = MEDIUM_TIER
        n_tok = r.randint(*t["token_count_range"])
        tokens = self._make_tokens(n_tok, *t["token_confidence_range"])
        n_cols = r.choice(t["n_columns_choices"])
        has_stamps = r.random() < t["has_stamps_prob"]
        has_tables = r.random() < t["has_tables_prob"]
        p_ar = r.uniform(*t["p_arabic_range"])
        p_en = min(1.0 - p_ar, r.uniform(*t["p_english_range"]))
        dist = r.uniform(*t["policy_ref_distance_range"])
        has_ref = r.random() < 0.75
        return DocumentFeatures(
            document_id=doc_id,
            tokens=tokens,
            layout=LayoutFeatures(
                n_columns=n_cols,
                has_overlapping_stamps=has_stamps,
                has_tables=has_tables,
                handwritten_ratio=r.uniform(*t["handwritten_ratio_range"]),
            ),
            language=LanguageStats(p_arabic=round(p_ar, 4), p_english=round(p_en, 4)),
            policy_ref=PolicyRefFeatures(
                extracted_ref=f"POL-2024-v{r.choice(['2.8', '3.2'])}" if has_ref else None,
                nearest_cosine_distance=round(dist, 4) if has_ref else None,
            ),
        )

    def _make_hard(self, doc_id: str) -> DocumentFeatures:
        r = self._rng
        t = HARD_TIER
        n_tok = r.randint(*t["token_count_range"])
        tokens = self._make_tokens(n_tok, *t["token_confidence_range"])
        has_tables = r.random() < t["has_tables_prob"]
        p_ar = r.uniform(*t["p_arabic_range"])
        p_en = min(1.0, r.uniform(*t["p_english_range"]))
        has_ref = r.random() > t["policy_ref_missing_prob"]
        dist = r.uniform(*t["policy_ref_distance_range"]) if has_ref else None
        return DocumentFeatures(
            document_id=doc_id,
            tokens=tokens,
            layout=LayoutFeatures(
                n_columns=t["n_columns"],
                has_overlapping_stamps=t["has_stamps"],
                has_tables=has_tables,
                handwritten_ratio=r.uniform(*t["handwritten_ratio_range"]),
            ),
            language=LanguageStats(p_arabic=round(p_ar, 4), p_english=round(p_en, 4)),
            policy_ref=PolicyRefFeatures(
                extracted_ref=f"POL-??" if has_ref else None,
                nearest_cosine_distance=round(dist, 4) if dist else None,
            ),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_tokens(
        self, n: int, conf_min: float, conf_max: float
    ) -> List[TokenFeature]:
        return [
            TokenFeature(
                token_id=f"t{i+1:03d}",
                text=f"word{i+1}",
                confidence=round(self._rng.uniform(conf_min, conf_max), 4),
            )
            for i in range(n)
        ]
