from fastapi.testclient import TestClient

from graphrag_mcp.api import create_app
from graphrag_mcp.models import Document
from graphrag_mcp.orchestrator import MultiAgentOrchestrator


def test_multi_agent_orchestrator_end_to_end():
    orch = MultiAgentOrchestrator(max_steps=8)
    orch.ingest_documents([
        Document(
            doc_id="d1",
            content="SupervisorAgent routes to ResearcherAgent. ResearcherAgent uses GraphRAG for multi-hop reasoning.",
        )
    ])
    resp = orch.run("How does SupervisorAgent work with GraphRAG and what is 10 + 5?")
    assert resp.verified is True
    assert resp.entities_discovered >= 2
    assert resp.tool_calls >= 2
    assert "15" in resp.answer


def test_fastapi_and_mcp_endpoints():
    client = TestClient(create_app())
    assert client.get("/health").status_code == 200
    assert client.post("/query", json={"query": "test"}).status_code == 400

    ing = client.post(
        "/ingest",
        json={"documents": [{"doc_id": "d1", "content": "GraphRAG uses PageRank to rank entities."}]},
    )
    assert ing.status_code == 200
    assert ing.json()["graph_nodes"] >= 2

    q = client.post("/query", json={"query": "What does GraphRAG use?"})
    assert q.status_code == 200
    assert q.json()["verified"] is True

    mcp_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert mcp_res.status_code == 200
    assert len(mcp_res.json()["result"]["tools"]) >= 4
