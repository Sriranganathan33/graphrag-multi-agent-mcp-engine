"""MCP-compatible JSON-RPC 2.0 Tool Registry with schema validation and audit logging."""

from __future__ import annotations

import ast
import operator
import time
from collections.abc import Callable
from typing import Any

from graphrag_mcp.knowledge_graph import KnowledgeGraphIndex
from graphrag_mcp.models import MCPRequest, MCPResponse, MCPToolDefinition, ToolAuditRecord

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError("Unsupported mathematical expression")


class MCPToolRegistry:
    """Implements MCP-style `tools/list` and `tools/call` JSON-RPC 2.0 dispatch with audit trails."""

    def __init__(self, graph: KnowledgeGraphIndex) -> None:
        self.graph = graph
        self._tools: dict[str, tuple[MCPToolDefinition, Callable[[dict[str, Any]], Any]]] = {}
        self._register_builtin_tools()

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        definition = MCPToolDefinition(name=name, description=description, input_schema=input_schema)
        self._tools[name] = (definition, handler)

    def _register_builtin_tools(self) -> None:
        self.register(
            name="graph_search",
            description="Traverse the Knowledge Graph via k-hop BFS from query-matched seed entities.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k_hops": {"type": "integer", "default": 2},
                },
                "required": ["query"],
            },
            handler=lambda args: self.graph.retrieve_subgraph(
                query=str(args["query"]),
                k_hops=int(args.get("k_hops", 2)),
            ).model_dump(),
        )

        self.register(
            name="entity_neighbors",
            description="Return incoming and outgoing edges with evidence for a specific entity.",
            input_schema={
                "type": "object",
                "properties": {"entity": {"type": "string"}},
                "required": ["entity"],
            },
            handler=lambda args: self.graph.get_neighbors(str(args["entity"])),
        )

        self.register(
            name="community_summary",
            description="Return structural summary and PageRank hub entities for a graph community.",
            input_schema={
                "type": "object",
                "properties": {"community_id": {"type": "integer"}},
                "required": ["community_id"],
            },
            handler=lambda args: {"summary": self.graph.summarize_community(int(args["community_id"]))},
        )

        self.register(
            name="safe_calculator",
            description="Safely evaluate arithmetic expressions using AST parsing (no eval).",
            input_schema={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            handler=lambda args: {
                "result": round(
                    _safe_eval_expr(ast.parse(str(args["expression"]), mode="eval").body), 6
                )
            },
        )

    def list_tools(self) -> list[MCPToolDefinition]:
        return [defn for defn, _ in self._tools.values()]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[Any, ToolAuditRecord]:
        t0 = time.perf_counter()
        if name not in self._tools:
            latency = round((time.perf_counter() - t0) * 1000, 3)
            audit = ToolAuditRecord(
                tool_name=name,
                arguments=arguments,
                success=False,
                latency_ms=latency,
                output_preview=f"Unknown tool: {name}",
            )
            raise KeyError(f"Unknown MCP tool: {name}")

        defn, handler = self._tools[name]
        required = defn.input_schema.get("required", [])
        for req in required:
            if req not in arguments:
                raise ValueError(f"Missing required argument '{req}' for tool '{name}'")

        result = handler(arguments)
        latency = round((time.perf_counter() - t0) * 1000, 3)
        audit = ToolAuditRecord(
            tool_name=name,
            arguments=arguments,
            success=True,
            latency_ms=latency,
            output_preview=str(result)[:160],
        )
        return result, audit

    def handle_jsonrpc(self, req: MCPRequest) -> MCPResponse:
        if req.method == "tools/list":
            return MCPResponse(
                id=req.id,
                result={"tools": [t.model_dump() for t in self.list_tools()]},
            )
        if req.method == "tools/call":
            tool_name = str(req.params.get("name", ""))
            arguments = dict(req.params.get("arguments", {}))
            try:
                output, _ = self.call_tool(tool_name, arguments)
                return MCPResponse(id=req.id, result={"content": output})
            except Exception as exc:
                return MCPResponse(
                    id=req.id,
                    error={"code": -32602, "message": str(exc)},
                )
        return MCPResponse(
            id=req.id,
            error={"code": -32601, "message": f"Method not found: {req.method}"},
        )
