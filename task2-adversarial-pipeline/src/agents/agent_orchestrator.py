"""
Agent Orchestrator
==================
LangGraph-based coordination of the multi-agent pipeline.

State machine:
  START
    │
    ▼
  ADJUSTER ──────────────────────────────────┐
    │                                         │
    │ decision = ESCALATE or APPROVE/DENY     │ decision = PASS (no escalation)
    ▼                                         │
  ADVERSARY                                  │
    │                                         │
    │ attack_success = True                  │
    ▼                                         │
  ARBITER                                    │
    │                                         │
    │ post_mortem_required = True            │
    ▼                                         │
  POST_MORTEM                                │
    │                                         │
    └───────────────────────────────────────►│
                                              ▼
                                            END

LangGraph note:
--------------
The graph is defined using `StateGraph` with typed state transitions.
In production, nodes call agents which may call LLMs.  In the scaffold,
all nodes run deterministically so tests don't need API keys.

Usage:
    orchestrator = AgentOrchestrator()
    result = orchestrator.run(document_data, rag_policy)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from src.agents.adjuster_agent import AdjusterAgent
from src.agents.adversary_agent import AdversaryAgent
from src.agents.arbiter_agent import ArbiterAgent
from src.agents.post_mortem_agent import PostMortemAgent
from src.agents.schemas import (
    AdjudicationResult,
    AdversarialReport,
    ArbitrationResult,
    ClaimDecision,
    PostMortemReport,
)


class PipelineStage(str, Enum):
    START = "start"
    ADJUSTER = "adjuster"
    ADVERSARY = "adversary"
    ARBITER = "arbiter"
    POST_MORTEM = "post_mortem"
    END = "end"


@dataclass
class PipelineState:
    """
    Immutable-style state object passed between graph nodes.

    Each stage reads from state and writes to it via the node functions.
    This mirrors the LangGraph StateGraph pattern.
    """
    document_data: Dict[str, Any] = field(default_factory=dict)
    rag_policy: Dict[str, Any] = field(default_factory=dict)

    # Populated as the pipeline progresses
    adjudication: Optional[AdjudicationResult] = None
    adversarial_report: Optional[AdversarialReport] = None
    arbitration: Optional[ArbitrationResult] = None
    post_mortem: Optional[PostMortemReport] = None

    current_stage: PipelineStage = PipelineStage.START
    stage_history: List[PipelineStage] = field(default_factory=list)
    error: Optional[str] = None

    def advance(self, stage: PipelineStage) -> "PipelineState":
        self.stage_history.append(self.current_stage)
        self.current_stage = stage
        return self


@dataclass
class PipelineResult:
    """Final output of the orchestrator after all stages complete."""
    document_id: str
    claim_id: str
    stages_executed: List[str]
    adjudication: AdjudicationResult
    adversarial_report: Optional[AdversarialReport] = None
    arbitration: Optional[ArbitrationResult] = None
    post_mortem: Optional[PostMortemReport] = None
    system_was_updated: bool = False
    error: Optional[str] = None

    @property
    def final_decision(self) -> ClaimDecision:
        if self.arbitration:
            return self.arbitration.final_decision
        return self.adjudication.decision


class AgentOrchestrator:
    """
    Orchestrates the multi-agent pipeline using a LangGraph-style state machine.

    In production, replace `_run_graph()` with a proper LangGraph `StateGraph`
    with conditional edges.  The scaffold implements the same routing logic
    imperatively for clarity and testability.

    Parameters
    ----------
    adjuster      : AdjusterAgent instance
    adversary     : AdversaryAgent instance
    arbiter       : ArbiterAgent instance
    post_mortem   : PostMortemAgent instance

    LangGraph integration points:
        graph = StateGraph(PipelineState)
        graph.add_node("adjuster", self._node_adjuster)
        graph.add_node("adversary", self._node_adversary)
        graph.add_node("arbiter", self._node_arbiter)
        graph.add_node("post_mortem", self._node_post_mortem)
        graph.add_conditional_edges("adjuster", self._route_from_adjuster)
        graph.add_conditional_edges("adversary", self._route_from_adversary)
        graph.add_conditional_edges("arbiter", self._route_from_arbiter)
        graph.set_entry_point("adjuster")
        compiled = graph.compile()
    """

    def __init__(
        self,
        adjuster: Optional[AdjusterAgent] = None,
        adversary: Optional[AdversaryAgent] = None,
        arbiter: Optional[ArbiterAgent] = None,
        post_mortem: Optional[PostMortemAgent] = None,
        graph_validator=None,
    ) -> None:
        self.adjuster = adjuster or AdjusterAgent()
        self.adversary = adversary or AdversaryAgent(graph_validator=graph_validator)
        self.arbiter = arbiter or ArbiterAgent()
        self.post_mortem = post_mortem or PostMortemAgent()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        document_data: Dict[str, Any],
        rag_policy: Dict[str, Any],
    ) -> PipelineResult:
        """
        Run the full multi-agent pipeline on a single claim document.

        Parameters
        ----------
        document_data : Structured OCR extraction
        rag_policy    : RAG-retrieved policy metadata

        Returns
        -------
        PipelineResult with all agent outputs and the final decision.
        """
        state = PipelineState(document_data=document_data, rag_policy=rag_policy)
        state = self._run_graph(state)

        return PipelineResult(
            document_id=document_data.get("document_id", ""),
            claim_id=document_data.get("claim_id", ""),
            stages_executed=[s.value for s in state.stage_history] + [state.current_stage.value],
            adjudication=state.adjudication,
            adversarial_report=state.adversarial_report,
            arbitration=state.arbitration,
            post_mortem=state.post_mortem,
            system_was_updated=bool(
                state.post_mortem and state.post_mortem.system_updated
            ),
            error=state.error,
        )

    # ------------------------------------------------------------------
    # Graph execution (imperative LangGraph equivalent)
    # ------------------------------------------------------------------

    def _run_graph(self, state: PipelineState) -> PipelineState:
        """
        Execute the state machine by calling each node in sequence.

        This is a direct implementation of what LangGraph's compiled graph
        would do.  Replace with `compiled.invoke(state)` in production.
        """
        try:
            # Node 1: Adjuster
            state = self._node_adjuster(state)
            next_node = self._route_from_adjuster(state)

            if next_node == PipelineStage.END:
                return state.advance(PipelineStage.END)

            # Node 2: Adversary
            state = self._node_adversary(state)
            next_node = self._route_from_adversary(state)

            if next_node == PipelineStage.END:
                return state.advance(PipelineStage.END)

            # Node 3: Arbiter
            state = self._node_arbiter(state)
            next_node = self._route_from_arbiter(state)

            if next_node == PipelineStage.END:
                return state.advance(PipelineStage.END)

            # Node 4: Post-Mortem
            state = self._node_post_mortem(state)
            return state.advance(PipelineStage.END)

        except Exception as exc:
            state.error = str(exc)
            state.current_stage = PipelineStage.END
            return state

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------

    def _node_adjuster(self, state: PipelineState) -> PipelineState:
        state.advance(PipelineStage.ADJUSTER)
        state.adjudication = self.adjuster.adjudicate(
            document_data=state.document_data,
            rag_policy=state.rag_policy,
        )
        return state

    def _node_adversary(self, state: PipelineState) -> PipelineState:
        state.advance(PipelineStage.ADVERSARY)
        state.adversarial_report = self.adversary.attack(
            adjudication=state.adjudication,
            document_data=state.document_data,
            rag_policy=state.rag_policy,
        )
        return state

    def _node_arbiter(self, state: PipelineState) -> PipelineState:
        state.advance(PipelineStage.ARBITER)
        state.arbitration = self.arbiter.arbitrate(
            adjudication=state.adjudication,
            adversarial_report=state.adversarial_report,
        )
        return state

    def _node_post_mortem(self, state: PipelineState) -> PipelineState:
        state.advance(PipelineStage.POST_MORTEM)
        state.post_mortem = self.post_mortem.analyze(
            arbitration=state.arbitration,
            adjudication=state.adjudication,
            adversarial_report=state.adversarial_report,
            document_data=state.document_data,
        )
        return state

    # ------------------------------------------------------------------
    # Conditional edge routing (mirrors LangGraph add_conditional_edges)
    # ------------------------------------------------------------------

    @staticmethod
    def _route_from_adjuster(state: PipelineState) -> PipelineStage:
        """
        After the Adjuster runs, decide whether to invoke the Adversary.

        Routes to Adversary if:
        - Decision is ESCALATE (adjuster itself flagged uncertainty)
        - Adjuster confidence is low (< 0.7)
        - Adjuster found suspicious patterns

        Routes to END if:
        - Adjuster is confident (>= 0.7) and decision is APPROVE or DENY
        """
        adj = state.adjudication
        if adj is None:
            return PipelineStage.END

        if adj.decision == ClaimDecision.ESCALATE:
            return PipelineStage.ADVERSARY
        if adj.confidence < 0.7:
            return PipelineStage.ADVERSARY
        # High-value claims always go through adversarial review
        if (adj.total_claim_amount or 0) > 50_000:
            return PipelineStage.ADVERSARY
        return PipelineStage.END

    @staticmethod
    def _route_from_adversary(state: PipelineState) -> PipelineStage:
        """
        After the Adversary runs, decide whether to invoke the Arbiter.

        Routes to Arbiter if attack was successful.
        Routes to END otherwise (Adversary found nothing concerning).
        """
        rep = state.adversarial_report
        if rep is None:
            return PipelineStage.END
        if rep.overall_attack_success:
            return PipelineStage.ARBITER
        return PipelineStage.END

    @staticmethod
    def _route_from_arbiter(state: PipelineState) -> PipelineStage:
        """
        After the Arbiter runs, decide whether to run Post-Mortem.

        Routes to Post-Mortem if Arbiter confirmed a failure.
        Routes to END otherwise.
        """
        arb = state.arbitration
        if arb is None:
            return PipelineStage.END
        if arb.post_mortem_required:
            return PipelineStage.POST_MORTEM
        return PipelineStage.END
