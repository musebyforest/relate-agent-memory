"""FastMCP server exposing AgentMesh Memory as MCP tools.

Run:  python -m agentmesh.server            # stdio (default)
      python -m agentmesh.server --http 8765  # streamable HTTP
"""

from __future__ import annotations

import argparse
import os
import sys

from fastmcp import FastMCP

from .memory import MemoryService
from .store import RelateStore

_store: RelateStore | None = None
_svc: MemoryService | None = None


def get_service() -> MemoryService:
    global _store, _svc
    if _svc is None:
        path = os.environ.get("AGENTMESH_DB")
        _store = RelateStore(path) if path else RelateStore()
        _svc = MemoryService(_store)
    return _svc


mcp = FastMCP(
    "AgentMesh Memory",
    instructions=(
        "Multi-agent shared graph memory on Relate (Neo4j embedded). "
        "remember() stores facts with provenance; recall() does hybrid "
        "vector+graph+keyword retrieval; audit_conflicts/propose_repair/"
        "apply_repair maintain auditable non-destructive supersession chains."
    ),
)


@mcp.tool
def remember(agent_id: str, text: str, kind: str = "fact",
             session_id: str | None = None, entities: list[str] | None = None,
             subject: str | None = None, predicate: str | None = None,
             value: str | None = None, source_kind: str = "agent_assertion",
             source_ref: str = "", source_trust: float = 0.6,
             confidence: float = 0.8, tool_call_id: str | None = None) -> dict:
    """Store a memory with provenance. Detects contradictions (same
    subject+predicate, different value -> CONTRADICTS edge + disputed status),
    support (same claim, different source -> SUPPORTS edge), and near-duplicates."""
    return get_service().remember(
        agent_id=agent_id, text=text, kind=kind, session_id=session_id,
        entities=entities or [], subject=subject, predicate=predicate,
        value=value, source_kind=source_kind, source_ref=source_ref,
        source_trust=source_trust, confidence=confidence,
        tool_call_id=tool_call_id)


@mcp.tool
def recall(query: str, agent_id: str | None = None, top_k: int = 8,
           hops: int = 2, include_disputed: bool = True) -> dict:
    """Hybrid retrieval: vector kNN (Relate vector index) + bounded graph
    expansion + keyword overlap, fused with Reciprocal Rank Fusion."""
    return get_service().recall(query, agent_id=agent_id, top_k=top_k,
                                hops=hops, include_disputed=include_disputed)


@mcp.tool
def trace_provenance(memory_id: str) -> dict:
    """Full provenance chain for a memory: writer agent, session, source,
    tool calls, entities, supports/contradicts, supersession chain, repairs."""
    return get_service().trace_provenance(memory_id)


@mcp.tool
def audit_conflicts() -> dict:
    """Scan the shared graph for contradictions, stale/orphan/low-trust
    memories and near-duplicates. Returns ranked issues with evidence ids."""
    return get_service().audit_conflicts()


@mcp.tool
def propose_repair(memory_id_a: str, memory_id_b: str) -> dict:
    """Deterministically score two conflicting memories and pick a winner.
    No mutation — use apply_repair to commit."""
    return get_service().propose_repair(memory_id_a, memory_id_b)


@mcp.tool
def apply_repair(memory_id_a: str, memory_id_b: str,
                 actor_agent_id: str = "auditor",
                 rationale: str | None = None) -> dict:
    """Apply a supersession repair: loser -> superseded (never deleted),
    SUPERSEDES edge, Repair node with scores_json, RESOLVES/PERFORMED edges."""
    return get_service().apply_repair(memory_id_a, memory_id_b,
                                      actor_agent_id=actor_agent_id,
                                      rationale=rationale)


@mcp.tool
def agent_briefing(agent_id: str, topic: str | None = None,
                   top_k: int = 10) -> dict:
    """What the shared graph knows about a topic for a (possibly new) agent:
    recall results plus facts shared in by other agents, open disputes, repairs."""
    return get_service().agent_briefing(agent_id, topic=topic, top_k=top_k)


@mcp.tool
def log_tool_call(agent_id: str, tool: str, summary: str,
                  session_id: str | None = None,
                  memory_text: str | None = None,
                  entities: list[str] | None = None,
                  subject: str | None = None, predicate: str | None = None,
                  value: str | None = None) -> dict:
    """Log a tool call with provenance; optionally store its result as a
    memory (source_kind=tool_call, trust 0.95) linked via EVIDENCES."""
    return get_service().log_tool_call(
        agent_id=agent_id, tool=tool, summary=summary, session_id=session_id,
        memory_text=memory_text, entities=entities or [], subject=subject,
        predicate=predicate, value=value)


@mcp.tool
def explore_entity(name: str, depth: int = 2) -> dict:
    """Entity neighborhood: memories about it, related entities, writer agents,
    disputes — via Cypher traversal."""
    return get_service().explore_entity(name, depth=depth)


@mcp.tool
def graph_stats() -> dict:
    """Node/relationship counts per label/type, memory status breakdown,
    store path/size, and index list."""
    return get_service().graph_stats()


def main() -> None:
    parser = argparse.ArgumentParser(prog="agentmesh.server")
    parser.add_argument("--http", type=int, metavar="PORT", default=None,
                        help="serve streamable HTTP on PORT instead of stdio")
    args = parser.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", host="0.0.0.0", port=args.http)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    sys.exit(main())
