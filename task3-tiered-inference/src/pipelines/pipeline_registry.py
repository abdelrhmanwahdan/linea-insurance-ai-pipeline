"""
Pipeline Registry
=================
Registry of all available pipelines with their cost and accuracy profiles.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class PipelineProfile(BaseModel):
    """Describes the cost/accuracy trade-off of one pipeline."""
    name: str
    description: str
    cost_per_doc_usd: float = Field(gt=0)
    typical_accuracy: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = Field(gt=0)
    suitable_for: str  # 'easy' | 'hard' | 'all'


FAST_RAIL_PROFILE = PipelineProfile(
    name="fast_rail",
    description="Standard OCR + RAG pipeline. Uses single-model OCR and retrieval-augmented policy lookup.",
    cost_per_doc_usd=0.001,
    typical_accuracy=0.930,
    avg_latency_ms=450.0,
    suitable_for="easy",
)

VLM_CONSENSUS_PROFILE = PipelineProfile(
    name="vlm_consensus",
    description="Multi-VLM majority voting pipeline. Sends document to N vision models and takes the weighted vote.",
    cost_per_doc_usd=0.025,
    typical_accuracy=0.995,
    avg_latency_ms=3500.0,
    suitable_for="hard",
)

MANUAL_REVIEW_PROFILE = PipelineProfile(
    name="manual_review",
    description="Human review queue. Used when VLM consensus fails to reach threshold.",
    cost_per_doc_usd=2.50,
    typical_accuracy=0.999,
    avg_latency_ms=300_000.0,  # 5 minutes average
    suitable_for="all",
)

PIPELINE_REGISTRY: Dict[str, PipelineProfile] = {
    "fast_rail": FAST_RAIL_PROFILE,
    "vlm_consensus": VLM_CONSENSUS_PROFILE,
    "manual_review": MANUAL_REVIEW_PROFILE,
}


def get_profile(pipeline_name: str) -> Optional[PipelineProfile]:
    return PIPELINE_REGISTRY.get(pipeline_name)


def list_profiles() -> List[PipelineProfile]:
    return list(PIPELINE_REGISTRY.values())
