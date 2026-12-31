from graphrag_mcp.knowledge_graph import KnowledgeGraphIndex
from graphrag_mcp.models import Document


def test_knowledge_graph_pagerank_and_communities():
    kg = KnowledgeGraphIndex()
    nodes, edges = kg.ingest_documents([
        Document(
            doc_id="d1",
            content="SupervisorAgent orchestrates ResearcherAgent. ResearcherAgent uses GraphSearch.",
        ),
        Document(
            doc_id="d2",
            content="VerifierAgent validates ResearcherAgent outputs.",
        ),
    ])
    assert nodes >= 3
    assert edges >= 3
    assert len(kg.communities) >= 1
    assert sum(n.pagerank for n in kg.nodes.values()) > 0.9


def test_khop_subgraph_traversal():
    kg = KnowledgeGraphIndex()
    kg.ingest_documents([
        Document(
            doc_id="d1",
            content="ServiceA depends on ServiceB. ServiceB connects to DatabaseC.",
        )
    ])
    sub = kg.retrieve_subgraph("ServiceA", k_hops=2)
    node_ids = {n.entity_id for n in sub.nodes}
    assert "servicea" in node_ids
    assert "serviceb" in node_ids
    assert "databasec" in node_ids
