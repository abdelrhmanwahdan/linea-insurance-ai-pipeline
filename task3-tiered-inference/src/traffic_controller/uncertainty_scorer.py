"""
Uncertainty Scorer
==================
Assigns a composite uncertainty score U ∈ [0, 1] to every document.

Mathematical definition
-----------------------
    U(doc) = w1*S_ocr + w2*S_layout + w3*S_language + w4*S_policy

Components:

  S_ocr — OCR confidence entropy
    Measures how uncertain the OCR is across all tokens.
    For each token with confidence p_i, its binary entropy is:
        H(p_i) = −(p_i·log₂(p_i) + (1−p_i)·log₂(1−p_i))
    H(0.99) ≈ 0.08  →  confident, contributes low uncertainty
    H(0.50) = 1.00  →  maximally uncertain
    H(0.20) ≈ 0.72  →  low-confidence, contributes high uncertainty

    S_ocr = (1/n) · Σ H(p_i)   ∈ [0, 1]

  S_layout — Layout complexity
    S_layout = (n_columns > 1)·0.3 + has_overlapping_stamps·0.3
             + has_tables·0.2 + handwritten_ratio·0.2

  S_language — Language mixing
    S_language = 1 − max(p_arabic, p_english)
    Pure single-language = 0,  50/50 mix = 0.5

  S_policy — Policy reference ambiguity
    = 1.0                            if no policy reference found
    = cosine_distance(ref, nearest)  if found  (in [0, 1])

Weights (tunable):
    w1=0.35, w2=0.25, w3=0.15, w4=0.25
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────────────────────
# Input / output schemas
# ──────────────────────────────────────────────────────────────────────────────


class TokenFeature(BaseModel):
    token_id: str
    text: str
    confidence: float = Field(ge=0.0, le=1.0)


class LayoutFeatures(BaseModel):
    n_columns: int = Field(default=1, ge=1)
    has_overlapping_stamps: bool = False
    has_tables: bool = False
    handwritten_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class LanguageStats(BaseModel):
    p_arabic: float = Field(default=0.0, ge=0.0, le=1.0)
    p_english: float = Field(default=0.0, ge=0.0, le=1.0)


class PolicyRefFeatures(BaseModel):
    extracted_ref: Optional[str] = None
    # Pre-computed cosine distance to nearest known policy (None = not found)
    nearest_cosine_distance: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class DocumentFeatures(BaseModel):
    """Input to the UncertaintyScorer."""
    document_id: str
    tokens: List[TokenFeature] = Field(default_factory=list)
    layout: LayoutFeatures = Field(default_factory=LayoutFeatures)
    language: LanguageStats = Field(default_factory=LanguageStats)
    policy_ref: PolicyRefFeatures = Field(default_factory=PolicyRefFeatures)


class UncertaintyComponents(BaseModel):
    """Breakdown of each sub-score for auditability."""
    s_ocr: float = Field(ge=0.0, le=1.0)
    s_layout: float = Field(ge=0.0, le=1.0)
    s_language: float = Field(ge=0.0, le=1.0)
    s_policy: float = Field(ge=0.0, le=1.0)


class UncertaintyScore(BaseModel):
    """Output of the UncertaintyScorer."""
    document_id: str
    score: float = Field(ge=0.0, le=1.0, description="U ∈ [0,1]. Higher = more uncertain.")
    components: UncertaintyComponents
    tier: str = Field(description="'easy' | 'medium' | 'hard'")

    @property
    def is_hard(self) -> bool:
        return self.score >= 0.7

    @property
    def is_easy(self) -> bool:
        return self.score < 0.4


# ──────────────────────────────────────────────────────────────────────────────
# Core scorer
# ──────────────────────────────────────────────────────────────────────────────


class UncertaintyScorer:
    """
    Scores each document on a [0, 1] uncertainty scale.

    Parameters
    ----------
    w_ocr      : weight for OCR entropy component      (default 0.35)
    w_layout   : weight for layout complexity           (default 0.25)
    w_language : weight for language mixing             (default 0.15)
    w_policy   : weight for policy reference ambiguity  (default 0.25)

    All weights must sum to 1.0.
    """

    DEFAULT_WEIGHTS = {
        "ocr": 0.35,
        "layout": 0.25,
        "language": 0.15,
        "policy": 0.25,
    }

    def __init__(
        self,
        w_ocr: float = 0.35,
        w_layout: float = 0.25,
        w_language: float = 0.15,
        w_policy: float = 0.25,
    ) -> None:
        total = w_ocr + w_layout + w_language + w_policy
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total:.4f}")
        self.w_ocr = w_ocr
        self.w_layout = w_layout
        self.w_language = w_language
        self.w_policy = w_policy

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, features: DocumentFeatures) -> UncertaintyScore:
        """Compute the uncertainty score for a single document."""
        s_ocr = self._compute_s_ocr(features.tokens)
        s_layout = self._compute_s_layout(features.layout)
        s_language = self._compute_s_language(features.language)
        s_policy = self._compute_s_policy(features.policy_ref)

        u = (
            self.w_ocr * s_ocr
            + self.w_layout * s_layout
            + self.w_language * s_language
            + self.w_policy * s_policy
        )
        u = max(0.0, min(1.0, u))

        tier = "hard" if u >= 0.7 else ("medium" if u >= 0.4 else "easy")

        return UncertaintyScore(
            document_id=features.document_id,
            score=round(u, 6),
            components=UncertaintyComponents(
                s_ocr=round(s_ocr, 6),
                s_layout=round(s_layout, 6),
                s_language=round(s_language, 6),
                s_policy=round(s_policy, 6),
            ),
            tier=tier,
        )

    def score_batch(
        self, documents: List[DocumentFeatures]
    ) -> List[UncertaintyScore]:
        return [self.score(doc) for doc in documents]

    # ------------------------------------------------------------------
    # Component calculations
    # ------------------------------------------------------------------

    @staticmethod
    def _binary_entropy(p: float) -> float:
        """
        H(p) = −(p·log₂(p) + (1−p)·log₂(1−p))

        Returns:
            0.0 at p=0 or p=1  (certain)
            1.0 at p=0.5        (maximally uncertain)
        """
        p = max(1e-10, min(1 - 1e-10, p))
        return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

    def _compute_s_ocr(self, tokens: List[TokenFeature]) -> float:
        """
        S_ocr = mean of binary entropy across all token confidences.

        Empty token list → 0.5 (unknown = medium uncertainty).
        """
        if not tokens:
            return 0.5
        return sum(self._binary_entropy(t.confidence) for t in tokens) / len(tokens)

    @staticmethod
    def _compute_s_layout(layout: LayoutFeatures) -> float:
        """
        S_layout = (n_columns > 1)·0.3 + stamps·0.3 + tables·0.2 + handwriting·0.2
        Clamped to [0, 1].
        """
        score = 0.0
        if layout.n_columns > 1:
            score += 0.3
        if layout.has_overlapping_stamps:
            score += 0.3
        if layout.has_tables:
            score += 0.2
        score += layout.handwritten_ratio * 0.2
        return min(1.0, score)

    @staticmethod
    def _compute_s_language(language: LanguageStats) -> float:
        """
        S_language = 1 − max(p_arabic, p_english)

        Pure single-language = 0.0
        50/50 mix            = 0.5
        All other languages  = up to 1.0
        """
        return 1.0 - max(language.p_arabic, language.p_english)

    @staticmethod
    def _compute_s_policy(policy_ref: PolicyRefFeatures) -> float:
        """
        S_policy = 1.0                         if no policy reference found
                 = cosine_distance to nearest   if found (caller provides this)
        """
        if policy_ref.extracted_ref is None:
            return 1.0
        if policy_ref.nearest_cosine_distance is None:
            return 0.8  # ref found but not matched
        return policy_ref.nearest_cosine_distance


# ──────────────────────────────────────────────────────────────────────────────
# Convenience constructors for common document types
# ──────────────────────────────────────────────────────────────────────────────


def make_easy_doc(doc_id: str = "DOC-EASY-001") -> DocumentFeatures:
    """A straightforward Arabic claim: high confidence, simple layout, clear policy."""
    return DocumentFeatures(
        document_id=doc_id,
        tokens=[
            TokenFeature(token_id=f"t{i}", text=f"word{i}", confidence=0.95)
            for i in range(20)
        ],
        layout=LayoutFeatures(n_columns=1, has_overlapping_stamps=False,
                               has_tables=False, handwritten_ratio=0.0),
        language=LanguageStats(p_arabic=0.95, p_english=0.05),
        policy_ref=PolicyRefFeatures(extracted_ref="POL-2024-v3.2",
                                      nearest_cosine_distance=0.05),
    )


def make_hard_doc(doc_id: str = "DOC-HARD-001") -> DocumentFeatures:
    """A complex mixed-language doc with stamps, tables, low OCR confidence."""
    return DocumentFeatures(
        document_id=doc_id,
        tokens=[
            TokenFeature(token_id=f"t{i}", text=f"word{i}", confidence=0.35)
            for i in range(20)
        ],
        layout=LayoutFeatures(n_columns=2, has_overlapping_stamps=True,
                               has_tables=True, handwritten_ratio=0.4),
        language=LanguageStats(p_arabic=0.50, p_english=0.45),
        policy_ref=PolicyRefFeatures(extracted_ref=None, nearest_cosine_distance=None),
    )
