"""CLI demo: seeds data/demo.rl, exercises every tool, writes site/trace.json.

Run: python -m agentmesh.demo
Exits non-zero if any assertion fails.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .memory import MemoryService
from .seed import seed as seed_store
from .store import RelateStore

DEMO_DB = "data/demo.rl"
TRACE_PATH = Path(__file__).resolve().parent.parent / "site" / "trace.json"

steps: list[dict] = []


def record(step: int, title: str, tool: str, inp: dict, out) -> None:
    steps.append({"step": step, "title": title, "tool": tool,
                  "input": inp, "output": out})
    print(f"\n=== Step {step}: {title} ===")
    print(f"tool: {tool}")
    print(json.dumps(inp, indent=2)[:800])
    print("->")
    print(json.dumps(out, indent=2, default=str)[:3000])


def graph_snapshot(svc: MemoryService) -> dict:
    raw_nodes = svc.store.execute(
        "MATCH (n) RETURN n.id AS key, labels(n) AS labels, properties(n) AS props")
    nodes = []
    for n in raw_nodes:
        props = dict(n.get("props") or {})
        props.pop("embedding", None)
        props.pop("tokens", None)
        nodes.append({"key": n["key"], "label": (n.get("labels") or ["?"])[0],
                      "props": props})
    edges = svc.store.execute(
        "MATCH (a)-[r]->(b) RETURN a.id AS source, b.id AS target, type(r) AS type")
    return {"nodes": nodes, "edges": edges}


def main() -> int:
    os.makedirs("data", exist_ok=True)
    if os.path.exists(DEMO_DB):
        os.remove(DEMO_DB)

    print("AgentMesh Memory demo — multi-agent shared graph memory on Relate")
    print(f"store: {DEMO_DB}")

    # 1. seed -------------------------------------------------------------
    info = seed_store(DEMO_DB)
    ids = info["memory_ids"]
    store = RelateStore(DEMO_DB)
    svc = MemoryService(store)
    record(1, "Seed Apollo launch scenario", "seed",
           {"store": DEMO_DB, "agents": ["researcher", "planner", "coder",
                                          "reviewer", "ops"]},
           {"memories": len(ids), "memory_ids": ids})

    # 2. recall ------------------------------------------------------------
    q = "When is the Apollo launch freeze and which API version should I use?"
    rec = svc.recall(q, agent_id="ops", top_k=8)
    record(2, "Hybrid recall surfaces both disputed answers", "recall",
           {"query": q, "agent_id": "ops", "top_k": 8}, rec)
    texts = [r["text"] for r in rec["results"]]
    assert any("December 20" in t or "December 18" in t for t in texts), \
        "recall should surface freeze-date memories"

    # 3. audit -------------------------------------------------------------
    audit = svc.audit_conflicts()
    record(3, "Audit finds contradiction issues", "audit_conflicts", {}, audit)
    contradictions = [i for i in audit["issues"] if i["type"] == "contradiction"]
    assert len(contradictions) >= 2, f"expected >=2 contradictions, got {len(contradictions)}"

    # 4. propose + apply repairs -------------------------------------------
    freeze_prop = svc.propose_repair(ids["freeze_researcher"], ids["freeze_planner"])
    record(4, "Propose repair: launch freeze conflict", "propose_repair",
           {"memory_id_a": ids["freeze_researcher"],
            "memory_id_b": ids["freeze_planner"]}, freeze_prop)
    freeze_fix = svc.apply_repair(ids["freeze_researcher"], ids["freeze_planner"],
                                  actor_agent_id="reviewer")
    record(4, "Apply repair: launch freeze conflict", "apply_repair",
           {"memory_id_a": ids["freeze_researcher"],
            "memory_id_b": ids["freeze_planner"], "actor_agent_id": "reviewer"},
           freeze_fix)
    assert freeze_fix["winner_id"] == ids["freeze_researcher"], \
        "researcher's document-sourced Dec 20 claim should win"

    api_prop = svc.propose_repair(ids["api_coder_new"], ids["api_coder_old"])
    record(4, "Propose repair: API version conflict", "propose_repair",
           {"memory_id_a": ids["api_coder_new"], "memory_id_b": ids["api_coder_old"]},
           api_prop)
    api_fix = svc.apply_repair(ids["api_coder_new"], ids["api_coder_old"],
                               actor_agent_id="reviewer")
    record(4, "Apply repair: API version conflict", "apply_repair",
           {"memory_id_a": ids["api_coder_new"], "memory_id_b": ids["api_coder_old"],
            "actor_agent_id": "reviewer"}, api_fix)
    assert api_fix["winner_id"] == ids["api_coder_new"], \
        "tool-call-verified v2 claim should win"

    # 5. recall again -------------------------------------------------------
    rec2 = svc.recall(q, agent_id="ops", top_k=8)
    record(5, "Recall after repair: resolved answers only", "recall",
           {"query": q, "agent_id": "ops", "top_k": 8}, rec2)
    live_texts = [r["text"] for r in rec2["results"]]
    assert any("December 20" in t for t in live_texts)
    assert any("v2" in t for t in live_texts)
    assert not any("December 18" in t for t in live_texts), \
        "superseded planner claim must not appear"
    assert not any("v1" in t and "api.apollo.dev/v1" in t for t in live_texts)

    # 6. agent briefing -----------------------------------------------------
    brief = svc.agent_briefing("ops", topic="Apollo launch")
    record(6, "Briefing for a new agent: shared-in facts + repairs",
           "agent_briefing", {"agent_id": "ops", "topic": "Apollo launch"}, brief)
    assert brief["shared_in"], "briefing should surface facts written by other agents"

    # 7. provenance trace ----------------------------------------------------
    trace = svc.trace_provenance(freeze_fix["winner_id"])
    record(7, "Trace provenance of the winning freeze memory",
           "trace_provenance", {"memory_id": freeze_fix["winner_id"]}, trace)
    assert trace.get("repairs"), "provenance should include the Repair node"
    assert trace.get("sources"), "provenance should include Source"

    # 8. stats + graph snapshot ----------------------------------------------
    stats = svc.graph_stats()
    record(8, "Graph stats", "graph_stats", {}, stats)
    snapshot = graph_snapshot(svc)

    store.close()

    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    trace_doc = {
        "meta": {
            "title": "AgentMesh Memory — Relate hackathon demo",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "store": DEMO_DB,
            "embedder": stats.get("embedder"),
        },
        "steps": steps,
        "graph": snapshot,
    }
    TRACE_PATH.write_text(json.dumps(trace_doc, indent=2, default=str))
    print(f"\nwrote {TRACE_PATH}")
    print("\nDEMO OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
