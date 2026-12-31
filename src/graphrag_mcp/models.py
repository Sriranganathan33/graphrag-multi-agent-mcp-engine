"""Typed Pydantic v2 models for Knowledge Graph, MCP JSON-RPC, and Multi-Agent Blackboard."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(default="")
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphNode(BaseModel):
    entity_id: str
    name: str
    entity_type: str = "CONCEPT"
    degree: int = 0
    pagerank: float = 0.0
    community_id: int = 0
    source_docs: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    source: str
    relation: str
    target: str
    weight: float = 1.0
    doc_id: str = ""
    evidence: str = ""


class SubgraphResult(BaseModel):
    seed_entities: list[str] = Field(default_factory=list)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    community_summaries: list[str] = Field(default_factory=list)


class MCPToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class MCPRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int = 1
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class MCPResponse(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int = 1
    result: Any = None
    error: dict[str, Any] | None = None


class ToolAuditRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    success: bool
    latency_ms: float
    output_preview: str = ""


class AgentMessage(BaseModel):
    step: int
    agent: str
    role: str
    content: str
    latency_ms: float = 0.0


class BlackboardState(BaseModel):
    query: str
    subtasks: list[str] = Field(default_factory=list)
    subgraph: SubgraphResult = Field(default_factory=SubgraphResult)
    tool_audits: list[ToolAuditRecord] = Field(default_factory=list)
    messages: list[AgentMessage] = Field(default_factory=list)
    draft_answer: str = ""
    verified: bool = False
    verification_score: float = 0.0
    steps_used: int = 0
    max_steps: int = 8


class OrchestratorResponse(BaseModel):
    query: str
    answer: str
    verified: bool
    verification_score: float
    entities_discovered: int
    edges_traversed: int
    tool_calls: int
    total_latency_ms: float
    blackboard: BlackboardState
