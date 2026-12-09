"""Smoke-test the AgentMesh MCP server over stdio.

Spawns `python -m agentmesh.server`, lists tools, and calls
remember / recall / audit_conflicts. Run:
    python scripts/mcp_smoke.py [db-path]
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    tempfile.mkdtemp(), "smoke.rl")


async def main() -> int:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentmesh.server"],
        env={**os.environ, "AGENTMESH_DB": DB, "PYTHONPATH": str(ROOT)},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            print(f"tools ({len(names)}): {names}")
            assert len(names) == 10, f"expected 10 tools, got {names}"

            r = await session.call_tool("remember", {
                "agent_id": "smoke-agent", "text": "Smoke test fact: the sky is blue",
                "subject": "sky", "predicate": "color", "value": "blue",
                "entities": ["Sky"], "source_trust": 0.7})
            print("remember ->", r.content[0].text[:300])

            r = await session.call_tool("recall", {"query": "sky color", "top_k": 3})
            print("recall ->", r.content[0].text[:400])

            r = await session.call_tool("audit_conflicts", {})
            print("audit ->", r.content[0].text[:300])

            r = await session.call_tool("graph_stats", {})
            print("stats ->", r.content[0].text[:300])
    print("MCP SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
