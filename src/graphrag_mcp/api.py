"""FastAPI service with GraphRAG endpoints and MCP JSON-RPC 2.0 endpoint."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graphrag_mcp.models import Document, MCPRequest, MCPResponse, OrchestratorResponse
from graphrag_mcp.orchestrator import MultiAgentOrchestrator


class IngestRequest(BaseModel):
    documents: list[Document] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    documents_indexed: int
    graph_nodes: int
    graph_edges: int
    communities: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)


def create_app(max_steps: int = 8) -> FastAPI:
    app = FastAPI(
        title="GraphRAG + Multi-Agent Supervisor + MCP Engine",
        version="0.1.0",
    )
    orchestrator = MultiAgentOrchestrator(max_steps=max_steps)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "protocol": "mcp-jsonrpc-2.0"}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        nodes, edges = orchestrator.ingest_documents(req.documents)
        return IngestResponse(
            documents_indexed=len(orchestrator.graph.documents),
            graph_nodes=nodes,
            graph_edges=edges,
            communities=len(orchestrator.graph.communities),
        )

    @app.post("/query", response_model=OrchestratorResponse)
    def query(req: QueryRequest) -> OrchestratorResponse:
        if not orchestrator.graph.documents:
            raise HTTPException(status_code=400, detail="No documents indexed yet. Call /ingest first.")
        return orchestrator.run(req.query)

    @app.get("/graph/stats")
    def graph_stats() -> dict[str, int]:
        return {
            "documents": len(orchestrator.graph.documents),
            "nodes": len(orchestrator.graph.nodes),
            "edges": len(orchestrator.graph.edges),
            "communities": len(orchestrator.graph.communities),
        }

    @app.post("/mcp", response_model=MCPResponse)
    def mcp_endpoint(req: MCPRequest) -> MCPResponse:
        return orchestrator.mcp.handle_jsonrpc(req)

    return app


app = create_app()
