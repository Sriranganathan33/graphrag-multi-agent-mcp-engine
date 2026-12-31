"""Multi-Agent Supervisor-Worker Orchestrator with Shared Blackboard State & Budget Guardrails."""

from __future__ import annotations

import re
import time

from graphrag_mcp.knowledge_graph import KnowledgeGraphIndex
from graphrag_mcp.mcp_registry import MCPToolRegistry
from graphrag_mcp.models import (
    AgentMessage,
    BlackboardState,
    Document,
    OrchestratorResponse,
    SubgraphResult,
)

_MATH_EXPR_RE = re.compile(r"(\d+(?:\.\d+)?(?:\s*[+\-*/]\s*\d+(?:\.\d+)?)+)")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


class MultiAgentOrchestrator:
    """Coordinates Supervisor, Researcher, Analyst, and Verifier agents over a shared Blackboard."""

    def __init__(self, max_steps: int = 8) -> None:
        self.graph = KnowledgeGraphIndex()
        self.mcp = MCPToolRegistry(self.graph)
        self.max_steps = max_steps

    def ingest_documents(self, docs: list[Document]) -> tuple[int, int]:
        return self.graph.ingest_documents(docs)

    def run(self, query: str) -> OrchestratorResponse:
        t_start = time.perf_counter()
        state = BlackboardState(query=query, max_steps=self.max_steps)

        # 1. Supervisor decomposes task
        t0 = time.perf_counter()
        state.subtasks = [
            "Discover seed entities & traverse k-hop Knowledge Graph",
            "Analyze relational paths & community structure",
            "Verify synthesized claims against graph evidence",
        ]
        self._log_msg(
            state,
            agent="SupervisorAgent",
            role="planner",
            content=f"Planned {len(state.subtasks)} subtasks with max_steps={state.max_steps}.",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

        # 2. Researcher retrieves subgraph via MCP tool
        self._run_researcher(state, k_hops=2)

        # 3. Analyst synthesizes relational answer (and uses safe_calculator if math detected)
        self._run_analyst(state)

        # 4. Verifier checks groundedness; if low and budget allows, expand to k_hops=3
        self._run_verifier(state)
        if not state.verified and state.steps_used + 2 <= state.max_steps:
            self._run_researcher(state, k_hops=3)
            self._run_analyst(state)
            self._run_verifier(state)

        total_ms = round((time.perf_counter() - t_start) * 1000, 3)
        return OrchestratorResponse(
            query=query,
            answer=state.draft_answer,
            verified=state.verified,
            verification_score=state.verification_score,
            entities_discovered=len(state.subgraph.nodes),
            edges_traversed=len(state.subgraph.edges),
            tool_calls=len(state.tool_audits),
            total_latency_ms=total_ms,
            blackboard=state,
        )

    def _run_researcher(self, state: BlackboardState, k_hops: int) -> None:
        if state.steps_used >= state.max_steps:
            return
        t0 = time.perf_counter()
        raw_sub, audit = self.mcp.call_tool("graph_search", {"query": state.query, "k_hops": k_hops})
        state.tool_audits.append(audit)
        state.subgraph = SubgraphResult(**raw_sub)

        # Inspect neighbors of top PageRank hub if available
        if state.subgraph.nodes:
            top_hub = state.subgraph.nodes[0].entity_id
            _, nb_audit = self.mcp.call_tool("entity_neighbors", {"entity": top_hub})
            state.tool_audits.append(nb_audit)

        self._log_msg(
            state,
            agent="ResearcherAgent",
            role="retriever",
            content=(
                f"Traversed k={k_hops} hops: found {len(state.subgraph.nodes)} entities "
                f"and {len(state.subgraph.edges)} edges."
            ),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def _run_analyst(self, state: BlackboardState) -> None:
        if state.steps_used >= state.max_steps:
            return
        t0 = time.perf_counter()

        calc_note = ""
        m = _MATH_EXPR_RE.search(state.query)
        if m:
            expr = m.group(1)
            calc_out, calc_audit = self.mcp.call_tool("safe_calculator", {"expression": expr})
            state.tool_audits.append(calc_audit)
            calc_note = f" Computed `{expr} = {calc_out['result']}`."

        if not state.subgraph.edges and not state.subgraph.nodes:
            state.draft_answer = (
                f"No matching entities were found in the Knowledge Graph for this query.{calc_note}"
            )
        else:
            # Build concise multi-hop relational synthesis from graph edges + evidence
            edge_lines = []
            seen_ev = set()
            for edge in state.subgraph.edges[:5]:
                path_str = f"({edge.source} --[{edge.relation}]--> {edge.target})"
                if edge.evidence and edge.evidence not in seen_ev:
                    seen_ev.add(edge.evidence)
                    edge_lines.append(f"{path_str}: {edge.evidence}")
                else:
                    edge_lines.append(path_str)

            comm_note = (
                f" Graph context: {state.subgraph.community_summaries[0]}"
                if state.subgraph.community_summaries
                else ""
            )
            state.draft_answer = " ".join(edge_lines) + comm_note + calc_note

        self._log_msg(
            state,
            agent="AnalystAgent",
            role="synthesizer",
            content="Synthesized multi-hop relational answer from graph paths and communities.",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def _run_verifier(self, state: BlackboardState) -> None:
        if state.steps_used >= state.max_steps:
            return
        t0 = time.perf_counter()
        if not state.subgraph.nodes:
            state.verified = "No matching entities" in state.draft_answer
            state.verification_score = 1.0 if state.verified else 0.0
        else:
            evidence_tokens = set()
            for node in state.subgraph.nodes:
                evidence_tokens.update(_WORD_RE.findall(node.name.lower()))
            for edge in state.subgraph.edges:
                evidence_tokens.update(_WORD_RE.findall(edge.evidence.lower()))
                evidence_tokens.update(_WORD_RE.findall(edge.relation.lower()))

            ans_tokens = [t for t in _WORD_RE.findall(state.draft_answer.lower()) if len(t) > 2]
            if not ans_tokens:
                state.verification_score = 0.0
                state.verified = False
            else:
                supported = sum(1 for t in ans_tokens if t in evidence_tokens)
                state.verification_score = round(supported / len(ans_tokens), 4)
                state.verified = state.verification_score >= 0.55

        self._log_msg(
            state,
            agent="VerifierAgent",
            role="critic",
            content=f"Verification score={state.verification_score:.2f}, verified={state.verified}.",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    @staticmethod
    def _log_msg(
        state: BlackboardState,
        agent: str,
        role: str,
        content: str,
        latency_ms: float,
    ) -> None:
        state.steps_used += 1
        state.messages.append(
            AgentMessage(
                step=state.steps_used,
                agent=agent,
                role=role,
                content=content,
                latency_ms=round(latency_ms, 3),
            )
        )
