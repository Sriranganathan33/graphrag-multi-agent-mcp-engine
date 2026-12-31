from graphrag_mcp.knowledge_graph import KnowledgeGraphIndex
from graphrag_mcp.mcp_registry import MCPToolRegistry
from graphrag_mcp.models import Document, MCPRequest


def test_mcp_tools_list_and_call():
    kg = KnowledgeGraphIndex()
    kg.ingest_documents([Document(doc_id="d1", content="AgentX uses ToolY for retrieval.")])
    mcp = MCPToolRegistry(kg)

    list_resp = mcp.handle_jsonrpc(MCPRequest(id=1, method="tools/list"))
    tool_names = {t["name"] for t in list_resp.result["tools"]}
    assert {"graph_search", "entity_neighbors", "community_summary", "safe_calculator"} <= tool_names

    calc_resp = mcp.handle_jsonrpc(
        MCPRequest(id=2, method="tools/call", params={"name": "safe_calculator", "arguments": {"expression": "12 * 4 + 2"}})
    )
    assert calc_resp.error is None
    assert calc_resp.result["content"]["result"] == 50.0


def test_mcp_unknown_method_returns_jsonrpc_error():
    kg = KnowledgeGraphIndex()
    mcp = MCPToolRegistry(kg)
    resp = mcp.handle_jsonrpc(MCPRequest(id=99, method="tools/unknown"))
    assert resp.error is not None
    assert resp.error["code"] == -32601
