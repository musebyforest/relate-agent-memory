import asyncio
import os

import pytest

from agentmesh.memory import MemoryService
from agentmesh.seed import seed as seed_store
from agentmesh.store import RelateStore


@pytest.fixture()
def svc(tmp_path):
    store = RelateStore(str(tmp_path / "test.rl"))
    service = MemoryService(store)
    yield service
    store.close()


@pytest.fixture()
def seeded(tmp_path):
    path = str(tmp_path / "seed.rl")
    info = seed_store(path)
    store = RelateStore(path)
    service = MemoryService(store)
    yield service, info
    store.close()


def test_remember_recall_roundtrip(svc):
    res = svc.remember(
        agent_id="alice", text="The deploy freeze is Friday",
        subject="deploy", predicate="freeze_day", value="Friday",
        entities=["Deploy"], source_trust=0.8)
    assert res["memory_id"]
    out = svc.recall("deploy freeze Friday", top_k=5)
    assert out["count"] >= 1
    assert any("freeze" in r["text"].lower() for r in out["results"])
    top = out["results"][0]
    assert top["agent"]["id"] == "alice"
    assert top["source"]["trust"] == 0.8


def test_conflict_detection_on_write(svc):
    a = svc.remember(agent_id="a1", text="Budget is 100k",
                     subject="budget", predicate="amount", value="100k",
                     source_trust=0.7)
    b = svc.remember(agent_id="a2", text="Budget is 120k",
                     subject="budget", predicate="amount", value="120k",
                     source_trust=0.7)
    assert b["status"] == "conflict_detected"
    assert any(c["type"] == "contradiction" for c in b["conflicts"])
    # both memories now disputed
    for mid in (a["memory_id"], b["memory_id"]):
        row = svc.store.one(
            "MATCH (m:Memory {id: $id}) RETURN m.status AS s", {"id": mid})
        assert row["s"] == "disputed"
    # CONTRADICTS edge exists
    n = svc.store.scalar(
        "MATCH (:Memory {id: $a})-[:CONTRADICTS]-(:Memory {id: $b}) "
        "RETURN count(*) AS c",
        {"a": a["memory_id"], "b": b["memory_id"]})
    assert n >= 1


def test_supports_edge_on_same_claim(svc):
    a = svc.remember(agent_id="a1", text="Launch is Jan 15",
                     subject="launch", predicate="date", value="Jan 15",
                     source_trust=0.7, source_kind="document", source_ref="doc1")
    b = svc.remember(agent_id="a2", text="Launch is Jan 15 confirmed",
                     subject="launch", predicate="date", value="Jan 15",
                     source_trust=0.9, source_kind="user_message",
                     source_ref="msg1")
    assert b["status"] == "stored"
    n = svc.store.scalar(
        "MATCH (:Memory {id: $a})-[:SUPPORTS]-(:Memory {id: $b}) "
        "RETURN count(*) AS c",
        {"a": a["memory_id"], "b": b["memory_id"]})
    assert n >= 1


def test_audit_finds_seeded_conflicts(seeded):
    svc, info = seeded
    audit = svc.audit_conflicts()
    contradictions = [i for i in audit["issues"] if i["type"] == "contradiction"]
    assert len(contradictions) >= 2  # freeze date + api version
    subjects = {(i["subject"], i["predicate"]) for i in contradictions}
    assert ("apollo", "launch_freeze") in subjects
    assert ("apollo", "api_base_url") in subjects


def test_propose_and_apply_repair(seeded):
    svc, info = seeded
    ids = info["memory_ids"]
    prop = svc.propose_repair(ids["freeze_researcher"], ids["freeze_planner"])
    assert prop["winner_id"] in (ids["freeze_researcher"], ids["freeze_planner"])
    assert "components" in prop["winner"]

    fix = svc.apply_repair(ids["freeze_researcher"], ids["freeze_planner"],
                           actor_agent_id="reviewer")
    winner, loser = fix["winner_id"], fix["loser_id"]
    # loser superseded, not deleted
    row = svc.store.one(
        "MATCH (m:Memory {id: $id}) RETURN m.status AS s, m.valid_to AS vt",
        {"id": loser})
    assert row["s"] == "superseded" and row["vt"]
    wrow = svc.store.one(
        "MATCH (m:Memory {id: $id}) RETURN m.status AS s", {"id": winner})
    assert wrow["s"] == "active"
    # SUPERSEDES edge + Repair node + provenance preserved
    assert svc.store.scalar(
        "MATCH (:Memory {id: $w})-[:SUPERSEDES]->(:Memory {id: $l}) "
        "RETURN count(*) AS c", {"w": winner, "l": loser}) >= 1
    assert svc.store.scalar(
        "MATCH (r:Repair {winner_id: $w, loser_id: $l}) RETURN count(*) AS c",
        {"w": winner, "l": loser}) == 1
    trace = svc.trace_provenance(winner)
    assert trace["repairs"], "repair should appear in provenance chain"
    assert trace["supersession_chain"], "supersession chain should be walkable"


def test_agent_briefing_surfaces_shared_facts(seeded):
    svc, info = seeded
    brief = svc.agent_briefing("ops", topic="Apollo launch freeze")
    assert brief["agent_id"] == "ops"
    assert brief["shared_in"], "should include facts written by other agents"
    writers = {r["agent"]["id"] for r in brief["shared_in"]}
    assert writers - {"ops"}
    assert "briefing_text" in brief and len(brief["briefing_text"]) > 50


def test_trace_provenance_chain(seeded):
    svc, info = seeded
    mid = info["memory_ids"]["payments_owner"]
    tr = svc.trace_provenance(mid)
    assert tr["memory"]["id"] == mid
    assert tr["writers"] and tr["writers"][0]["id"] == "researcher"
    assert tr["sources"] and tr["sources"][0]["kind"] == "document"
    assert tr["entities"], "ABOUT edges -> entities expected"
    assert any("researcher" in line for line in tr["chain_text"])


def test_hybrid_recall_prefers_entity_linked(seeded):
    svc, info = seeded
    out = svc.recall("who owns the payments module", top_k=8)
    assert out["count"] >= 1
    top = out["results"][0]
    assert "payments" in top["text"].lower() or "alice" in top["text"].lower()
    # entity-linked memory should outrank unrelated ones
    texts = [r["text"] for r in out["results"]]
    assert any("Alice" in t for t in texts[:3])


def test_log_tool_call_with_memory(seeded):
    svc, _ = seeded
    out = svc.log_tool_call(
        agent_id="coder", tool="http_get",
        summary="GET /health -> 200",
        memory_text="Apollo status endpoint returns ok",
        entities=["Apollo"], subject="Apollo", predicate="status_endpoint",
        value="ok")
    assert out["tool_call_id"]
    assert out["memory"]["memory_id"]
    n = svc.store.scalar(
        "MATCH (:ToolCall {id: $t})-[:EVIDENCES]->(:Memory) RETURN count(*) AS c",
        {"t": out["tool_call_id"]})
    assert n == 1


def test_explore_entity(seeded):
    svc, _ = seeded
    out = svc.explore_entity("Apollo", depth=2)
    assert out["entity"] and out["entity"]["name"] == "Apollo"
    assert len(out["memories"]) >= 5
    names = {e["name"] for e in out["related_entities"]}
    assert "Postgres" in names or "Payments" in names


def test_persistence_across_reopen(tmp_path):
    path = str(tmp_path / "persist.rl")
    store = RelateStore(path)
    svc = MemoryService(store)
    svc.remember(agent_id="a", text="persistent fact about persistence",
                 subject="persistence", predicate="works", value="yes")
    store.close()

    store2 = RelateStore(path)
    svc2 = MemoryService(store2)
    out = svc2.recall("persistence works", top_k=5)
    assert any("persistent fact" in r["text"] for r in out["results"])
    store2.close()


def test_mcp_server_lists_ten_tools():
    from agentmesh import server
    tools = asyncio.run(server.mcp.list_tools())
    names = {t.name for t in tools}
    expected = {"remember", "recall", "trace_provenance", "audit_conflicts",
                "propose_repair", "apply_repair", "agent_briefing",
                "log_tool_call", "explore_entity", "graph_stats"}
    assert expected <= names, f"missing tools: {expected - names}"
