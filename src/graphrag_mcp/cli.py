"""CLI entrypoint for GraphRAG + Multi-Agent + MCP Engine."""

from __future__ import annotations

import argparse
import json

import uvicorn

from graphrag_mcp.models import Document
from graphrag_mcp.orchestrator import MultiAgentOrchestrator


def _demo_docs() -> list[Document]:
    return [
        Document(
            doc_id="doc_arch",
            title="GraphRAG Architecture",
            content=(
                "GraphRAG orchestrates KnowledgeGraphIndex and PageRank to rank hub entities. "
                "KnowledgeGraphIndex uses RelationExtractor to build directed triples."
            ),
        ),
        Document(
            doc_id="doc_mcp",
            title="MCP & Multi-Agent",
            content=(
                "SupervisorAgent routes tasks to ResearcherAgent and AnalystAgent. "
                "ResearcherAgent uses MCPToolRegistry to run graph_search. "
                "VerifierAgent validates AnalystAgent outputs against KnowledgeGraphIndex."
            ),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG + Multi-Agent + MCP CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run offline multi-agent GraphRAG demo")
    serve_p = sub.add_parser("serve", help="Start FastAPI + MCP server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.cmd == "demo":
        orch = MultiAgentOrchestrator()
        nodes, edges = orch.ingest_documents(_demo_docs())
        print(f"Built Knowledge Graph: {nodes} nodes, {edges} edges\n")
        resp = orch.run("How does ResearcherAgent use MCPToolRegistry and KnowledgeGraphIndex?")
        print(json.dumps(resp.model_dump(), indent=2))
    elif args.cmd == "serve":
        uvicorn.run("graphrag_mcp.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
