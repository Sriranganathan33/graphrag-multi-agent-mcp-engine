# Interview Guide: GraphRAG + Multi-Agent Supervisor + MCP

## 60-Second Pitch
> "I built a **GraphRAG + Multi-Agent Supervisor + MCP Tool Registry** engine. Unlike flat vector RAG that struggles with multi-hop entity relationships, it extracts `(subject, relation, object)` triples into a **Property Knowledge Graph**, runs **PageRank** and **community clustering**, and serves **k-hop BFS subgraphs** through an **MCP-compatible JSON-RPC 2.0 tool server**. A **SupervisorAgent** coordinates `ResearcherAgent`, `AnalystAgent`, and `VerifierAgent` over a shared **BlackboardState** with step-budget guardrails and full tool audit trails."

## Key Interview Talking Points
1. **Why GraphRAG over Flat Vector RAG?**
   - Flat chunk retrieval misses multi-hop bridges (`ServiceA -> ServiceB -> DatabaseC`) when no single chunk mentions both endpoints. GraphRAG traverses `k`-hop neighborhoods and surfaces community summaries.
2. **Why MCP (Model Context Protocol) JSON-RPC 2.0?**
   - Standardizing `tools/list` and `tools/call` decouples agent reasoning from tool implementations, enabling schema validation, audit logging, and safe sandboxing (e.g., AST-only math evaluation instead of `eval()`).
3. **Why Blackboard State + Step Budget Guardrails?**
   - Multi-agent loops can enter infinite retries. `BlackboardState.max_steps` enforces deterministic termination while keeping every agent's intermediate trace auditable.
