# GraphRAG + Multi-Agent Supervisor + MCP Tool Registry

A latest-trend **GraphRAG & Multi-Agent Orchestration Engine** implementing:
- **Property Knowledge Graph** with triple extraction, **PageRank** hub scoring, **Community Detection**, and **k-hop BFS Subgraph Retrieval**.
- **Multi-Agent Supervisor–Worker Architecture** (`SupervisorAgent`, `ResearcherAgent`, `AnalystAgent`, `VerifierAgent`) communicating via a shared **`BlackboardState`** with step-budget guardrails.
- **MCP-Compatible JSON-RPC 2.0 Tool Registry** (`/mcp`, `tools/list`, `tools/call`) with schema validation, AST-safe calculator, and full tool audit logging.

## Architecture

```mermaid
flowchart TD
    Q["User Query"] --> SUP["SupervisorAgent (Planner + Budget Guardrail)"]
    SUP --> RES["ResearcherAgent"]
    RES -->|MCP tools/call| MCP["MCPToolRegistry (JSON-RPC 2.0)"]
    MCP --> KG["KnowledgeGraphIndex (PageRank + Communities + k-hop BFS)"]
    RES --> BB["Shared BlackboardState"]
    BB --> ANA["AnalystAgent (Multi-Hop Path Synthesis)"]
    ANA --> VER{"VerifierAgent\nscore >= 0.55?"}
    VER -->|Yes| OUT["OrchestratorResponse + Audit Trail"]
    VER -->|No & budget remains| RES
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest
graphrag-mcp demo
graphrag-mcp serve --port 8000
```

See [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) for the full interview walkthrough and Q&A.
