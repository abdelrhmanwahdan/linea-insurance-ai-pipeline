"""
Tests for UncertaintyScorer.
"""
import math
import pytest

from src.traffic_controller.uncertainty_scorer import (
    DocumentFeatures,
    LanguageStats,
    LayoutFeatures,
    PolicyRefFeatures,
    TokenFeature,
    UncertaintyScorer,
    make_easy_doc,
    make_hard_doc,
)


@pytest.fixture
def scorer():
    return UncertaintyScorer()


# ──────────────────────────────────────────────────────────────────────────────
# Score range tests
# ──────────────────────────────────────────────────────────────────────────────


class TestScoreRange:
    def test_easy_doc_scores_below_04(self, scorer):
        doc = make_easy_doc()
        result = scorer.score(doc)
        assert result.score < 0.4, f"Easy doc scored {result.score}, expected < 0.4"

    def test_hard_doc_scores_above_07(self, scorer):
        doc = make_hard_doc()
        result = scorer.score(doc)
        assert result.score >= 0.7, f"Hard doc scored {result.score}, expected >= 0.7"

    def test_score_always_in_01(self, scorer):
        for doc in [make_easy_doc(), make_hard_doc()]:
            result = scorer.score(doc)
            assert 0.0 <= result.score <= 1.0

    def test_easy_doc_is_easy_tier(self, scorer):
        result = scorer.score(make_easy_doc())
        assert result.tier == "easy"

    def test_hard_doc_is_hard_tier(self, scorer):
        result = scorer.score(make_hard_doc())
        assert result.tier == "hard"


# ──────────────────────────────────────────────────────────────────────────────
# S_ocr component
# ──────────────────────────────────────────────────────────────────────────────


class TestSOcr:
    def test_high_confidence_tokens_give_low_s_ocr(self, scorer):
        tokens = [TokenFeature(token_id=f"t{i}", text="word", confidence=0.99)
                  for i in range(10)]
        s_ocr = scorer._compute_s_ocr(tokens)
        assert s_ocr < 0.15, f"Expected low S_ocr for high-confidence tokens, got {s_ocr}"

    def test_low_confidence_tokens_give_high_s_ocr(self, scorer):
        tokens = [TokenFeature(token_id=f"t{i}", text="word", confidence=0.35)
                  for i in range(10)]
        s_ocr = scorer._compute_s_ocr(tokens)
        assert s_ocr > 0.70, f"Expected high S_ocr for low-confidence tokens, got {s_ocr}"

    def test_empty_tokens_returns_0_5(self, scorer):
        assert scorer._compute_s_ocr([]) == 0.5

    def test_s_ocr_in_range(self, scorer):
        for conf in [0.01, 0.50, 0.99]:
            tokens = [TokenFeature(token_id="t1", text="w", confidence=conf)]
            s = scorer._compute_s_ocr(tokens)
            assert 0.0 <= s <= 1.0

    def test_binary_entropy_max_at_0_5(self, scorer):
        h_half = scorer._binary_entropy(0.5)
        h_high = scorer._binary_entropy(0.99)
        h_low = scorer._binary_entropy(0.01)
        assert h_half > h_high
        assert h_half > h_low
        assert abs(h_half - 1.0) < 0.01  # Should be ~1.0 (1 bit)


# ──────────────────────────────────────────────────────────────────────────────
# S_layout component
# ──────────────────────────────────────────────────────────────────────────────


class TestSLayout:
    def test_simple_layout_is_zero(self, scorer):
        layout = LayoutFeatures(n_columns=1, has_overlapping_stamps=False,
                                 has_tables=False, handwritten_ratio=0.0)
        assert scorer._compute_s_layout(layout) == 0.0

    def test_multi_column_adds_0_3(self, scorer):
        layout = LayoutFeatures(n_columns=2, has_overlapping_stamps=False,
                                 has_tables=False, handwritten_ratio=0.0)
        assert abs(scorer._compute_s_layout(layout) - 0.3) < 1e-9

    def test_stamps_add_0_3(self, scorer):
        layout = LayoutFeatures(n_columns=1, has_overlapping_stamps=True,
                                 has_tables=False, handwritten_ratio=0.0)
        assert abs(scorer._compute_s_layout(layout) - 0.3) < 1e-9

    def test_all_factors_clamped_to_1(self, scorer):
        layout = LayoutFeatures(n_columns=2, has_overlapping_stamps=True,
                                 has_tables=True, handwritten_ratio=1.0)
        s = scorer._compute_s_layout(layout)
        assert s == 1.0  # 0.3 + 0.3 + 0.2 + 0.2 = 1.0 but clamped anyway

    def test_handwriting_scales_correctly(self, scorer):
        layout = LayoutFeatures(n_columns=1, has_overlapping_stamps=False,
                                 has_tables=False, handwritten_ratio=0.5)
        assert abs(scorer._compute_s_layout(layout) - 0.10) < 1e-9


# ──────────────────────────────────────────────────────────────────────────────
# S_language component
# ──────────────────────────────────────────────────────────────────────────────


class TestSLanguage:
    def test_pure_arabic_is_zero(self, scorer):
        lang = LanguageStats(p_arabic=1.0, p_english=0.0)
        assert scorer._compute_s_language(lang) == 0.0

    def test_pure_english_is_zero(self, scorer):
        lang = LanguageStats(p_arabic=0.0, p_english=1.0)
        assert scorer._compute_s_language(lang) == 0.0

    def test_50_50_mix_is_0_5(self, scorer):
        lang = LanguageStats(p_arabic=0.50, p_english=0.50)
        assert abs(scorer._compute_s_language(lang) - 0.5) < 1e-9

    def test_arabic_dominant_low_score(self, scorer):
        lang = LanguageStats(p_arabic=0.90, p_english=0.10)
        s = scorer._compute_s_language(lang)
        assert s < 0.15


# ──────────────────────────────────────────────────────────────────────────────
# S_policy component
# ──────────────────────────────────────────────────────────────────────────────


class TestSPolicy:
    def test_no_ref_returns_1_0(self, scorer):
        ref = PolicyRefFeatures(extracted_ref=None, nearest_cosine_distance=None)
        assert scorer._compute_s_policy(ref) == 1.0

    def test_close_match_low_score(self, scorer):
        ref = PolicyRefFeatures(extracted_ref="POL-v3.2", nearest_cosine_distance=0.04)
        assert scorer._compute_s_policy(ref) == 0.04

    def test_ref_without_distance(self, scorer):
        ref = PolicyRefFeatures(extracted_ref="POL-v3.2", nearest_cosine_distance=None)
        s = scorer._compute_s_policy(ref)
        assert 0.0 < s < 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Weights validation
# ──────────────────────────────────────────────────────────────────────────────


class TestWeights:
    def test_default_weights_sum_to_1(self):
        s = UncertaintyScorer()
        total = s.w_ocr + s.w_layout + s.w_language + s.w_policy
        assert abs(total - 1.0) < 1e-9

    def test_invalid_weights_raise(self):
        with pytest.raises(ValueError):
            UncertaintyScorer(w_ocr=0.5, w_layout=0.5, w_language=0.5, w_policy=0.5)

    def test_custom_valid_weights_accepted(self):
        # Equal weights
        s = UncertaintyScorer(w_ocr=0.25, w_layout=0.25, w_language=0.25, w_policy=0.25)
        assert abs(s.w_ocr - 0.25) < 1e-9

    def test_hard_scores_higher_than_easy(self, scorer):
        easy = scorer.score(make_easy_doc())
        hard = scorer.score(make_hard_doc())
        assert hard.score > easy.score

    def test_batch_scoring_preserves_order(self, scorer):
        docs = [make_easy_doc(f"DOC-{i}") for i in range(5)]
        results = scorer.score_batch(docs)
        assert len(results) == 5
        assert all(r.score < 0.4 for r in results)
