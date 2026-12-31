"""GraphRAG Knowledge Graph: relation extraction, PageRank, community detection, and k-hop BFS traversal."""

from __future__ import annotations

import re
from collections import Counter, deque

from graphrag_mcp.models import Document, GraphEdge, GraphNode, SubgraphResult

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")

_RELATION_PATTERNS = [
    re.compile(
        r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3})\s+"
        r"(uses|depends on|connects to|orchestrates|reduces|improves|runs on|built with|"
        r"validates|routes to|stores|powers|produces|requires|integrates with|evaluates|replaces)\s+"
        r"([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3}|[a-z0-9_-]+(?:\s+[a-z0-9_-]+){0,2})",
        re.IGNORECASE,
    )
]


def _norm_id(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().lower())


def _tokenize(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 2}


class RelationExtractor:
    """Extracts structured (subject, relation, object) triples from unstructured text."""

    def extract_triples(self, doc: Document) -> list[tuple[str, str, str, str]]:
        triples: list[tuple[str, str, str, str]] = []
        sentences = [s.strip() for s in _SENTENCE_RE.split(doc.content) if len(s.strip()) > 10]

        for sent in sentences:
            matched = False
            for pat in _RELATION_PATTERNS:
                for m in pat.finditer(sent):
                    subj = m.group(1).strip(" ,.;:")
                    rel = m.group(2).strip().upper().replace(" ", "_")
                    obj = m.group(3).strip(" ,.;:")
                    if len(subj) >= 2 and len(obj) >= 2 and subj.lower() != obj.lower():
                        triples.append((subj, rel, obj, sent))
                        matched = True

            # Fallback: link prominent capitalized entities in the same sentence
            if not matched:
                caps = re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}(?:\s+[A-Z][A-Za-z0-9_-]{2,})?\b", sent)
                unique_caps = list(dict.fromkeys(caps))
                if len(unique_caps) >= 2:
                    triples.append((unique_caps[0], "RELATED_TO", unique_caps[1], sent))

        return triples


class KnowledgeGraphIndex:
    """In-memory Property Graph with PageRank, Community Clustering, and k-hop Subgraph Retrieval."""

    def __init__(self) -> None:
        self.extractor = RelationExtractor()
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self.adj: dict[str, list[GraphEdge]] = {}
        self.reverse_adj: dict[str, list[GraphEdge]] = {}
        self.documents: dict[str, Document] = {}
        self.communities: dict[int, list[str]] = {}

    def ingest_documents(self, docs: list[Document]) -> tuple[int, int]:
        for doc in docs:
            self.documents[doc.doc_id] = doc
            triples = self.extractor.extract_triples(doc)
            for subj, rel, obj, evidence in triples:
                s_id = _norm_id(subj)
                t_id = _norm_id(obj)
                self._ensure_node(s_id, subj, doc.doc_id)
                self._ensure_node(t_id, obj, doc.doc_id)
                edge = GraphEdge(
                    source=s_id,
                    relation=rel,
                    target=t_id,
                    weight=1.0,
                    doc_id=doc.doc_id,
                    evidence=evidence[:220],
                )
                self.edges.append(edge)
                self.adj.setdefault(s_id, []).append(edge)
                self.reverse_adj.setdefault(t_id, []).append(edge)

        self._recompute_graph_analytics()
        return len(self.nodes), len(self.edges)

    def _ensure_node(self, entity_id: str, name: str, doc_id: str) -> None:
        if entity_id not in self.nodes:
            self.nodes[entity_id] = GraphNode(
                entity_id=entity_id,
                name=name,
                source_docs=[doc_id],
            )
        else:
            if doc_id not in self.nodes[entity_id].source_docs:
                self.nodes[entity_id].source_docs.append(doc_id)

    def _recompute_graph_analytics(self) -> None:
        n = len(self.nodes)
        if n == 0:
            return

        # 1. Degree
        for eid, node in self.nodes.items():
            node.degree = len(self.adj.get(eid, [])) + len(self.reverse_adj.get(eid, []))

        # 2. PageRank (power iteration, d=0.85)
        d = 0.85
        pr = {eid: 1.0 / n for eid in self.nodes}
        for _ in range(25):
            new_pr = {eid: (1.0 - d) / n for eid in self.nodes}
            for eid in self.nodes:
                out_edges = self.adj.get(eid, [])
                if not out_edges:
                    share = d * pr[eid] / n
                    for target_id in new_pr:
                        new_pr[target_id] += share
                else:
                    share = d * pr[eid] / len(out_edges)
                    for edge in out_edges:
                        new_pr[edge.target] += share
            pr = new_pr

        for eid, score in pr.items():
            self.nodes[eid].pagerank = round(score, 6)

        # 3. Connected-component community detection (undirected)
        visited: set[str] = set()
        self.communities = {}
        comm_id = 0
        for eid in self.nodes:
            if eid in visited:
                continue
            queue = deque([eid])
            visited.add(eid)
            members: list[str] = []
            while queue:
                curr = queue.popleft()
                members.append(curr)
                self.nodes[curr].community_id = comm_id
                neighbors = [e.target for e in self.adj.get(curr, [])] + [
                    e.source for e in self.reverse_adj.get(curr, [])
                ]
                for nb in neighbors:
                    if nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
            self.communities[comm_id] = members
            comm_id += 1

    def find_seed_entities(self, query: str, top_k: int = 4) -> list[str]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.nodes:
            return []

        scored: list[tuple[float, str]] = []
        for eid, node in self.nodes.items():
            n_tokens = _tokenize(node.name)
            overlap = len(q_tokens & n_tokens)
            if overlap > 0:
                score = overlap + 2.0 * node.pagerank
                scored.append((score, eid))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [eid for _, eid in scored[:top_k]]

    def retrieve_subgraph(self, query: str, k_hops: int = 2, max_nodes: int = 16) -> SubgraphResult:
        seeds = self.find_seed_entities(query)
        if not seeds:
            return SubgraphResult()

        visited: set[str] = set(seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)

        while queue and len(visited) < max_nodes:
            curr, depth = queue.popleft()
            if depth >= k_hops:
                continue
            neighbors = [e.target for e in self.adj.get(curr, [])] + [
                e.source for e in self.reverse_adj.get(curr, [])
            ]
            for nb in neighbors:
                if nb not in visited and len(visited) < max_nodes:
                    visited.add(nb)
                    queue.append((nb, depth + 1))

        sub_nodes = sorted(
            (self.nodes[eid] for eid in visited),
            key=lambda n: n.pagerank,
            reverse=True,
        )
        sub_edges = [
            e for e in self.edges if e.source in visited and e.target in visited
        ]
        comm_ids = sorted({n.community_id for n in sub_nodes})
        summaries = [self.summarize_community(cid) for cid in comm_ids]

        return SubgraphResult(
            seed_entities=seeds,
            nodes=sub_nodes,
            edges=sub_edges,
            community_summaries=summaries,
        )

    def get_neighbors(self, entity_name_or_id: str) -> dict[str, list[dict[str, str]]]:
        eid = _norm_id(entity_name_or_id)
        outgoing = [
            {"relation": e.relation, "target": e.target, "evidence": e.evidence}
            for e in self.adj.get(eid, [])
        ]
        incoming = [
            {"source": e.source, "relation": e.relation, "evidence": e.evidence}
            for e in self.reverse_adj.get(eid, [])
        ]
        return {"outgoing": outgoing, "incoming": incoming}

    def summarize_community(self, community_id: int) -> str:
        members = self.communities.get(community_id, [])
        if not members:
            return f"Community {community_id}: empty."
        top_members = sorted(
            (self.nodes[m] for m in members),
            key=lambda n: n.pagerank,
            reverse=True,
        )[:5]
        rel_counts = Counter(
            e.relation for e in self.edges if e.source in members and e.target in members
        )
        top_rels = ", ".join(f"{r}({c})" for r, c in rel_counts.most_common(3)) or "NONE"
        names = ", ".join(n.name for n in top_members)
        return f"Community {community_id} ({len(members)} entities): key hubs=[{names}]; top relations=[{top_rels}]"
