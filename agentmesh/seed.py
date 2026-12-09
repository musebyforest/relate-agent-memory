"""Deterministic seed scenario: a team shipping the "Apollo" product launch.

All ids are fixed strings so demo assertions and tests are reproducible.
Used by `python -m agentmesh seed`, the demo, the web /api/reset endpoint,
and tests.
"""

from __future__ import annotations

from .memory import MemoryService

SESSIONS = {
    "researcher": "sess_researcher_1",
    "planner": "sess_planner_1",
    "coder": "sess_coder_old",
    "coder_new": "sess_coder_new",
    "reviewer": "sess_reviewer_1",
    "ops": "sess_ops_1",
}

# Fixed memory ids are assigned by wrapping remember() — remember() generates
# uuids, so we look memories up by their unique text afterwards.
TEXTS = {
    "freeze_researcher": "Apollo launch freeze is December 20, 2026",
    "freeze_planner": "Apollo launch freeze is December 18, 2026",
    "freeze_reviewer_support": "Launch plan v3 confirms Apollo launch freeze is December 20, 2026",
    "api_coder_new": "Apollo API base URL is https://api.apollo.dev/v2",
    "api_coder_old": "Apollo API base URL is https://api.apollo.dev/v1",
    "pricing": "Apollo pricing has three tiers: Starter, Team, and Enterprise",
    "payments_owner": "Alice owns the payments module for Apollo",
    "postgres_decision": "Team decided to use Postgres for Apollo billing",
    "standup_pref": "Team prefers standup meetings at 09:30",
    "beta_event": "Beta cohort onboarded 40 design partners for Apollo",
    "launch_event": "Apollo public launch is scheduled for January 15, 2027",
    "docs_owner": "Bob owns Apollo API documentation",
}


def seed(store_path: str | None = None) -> dict:
    """Seed a fresh store. Returns a dict of labelled memory ids."""
    from .store import RelateStore

    store = RelateStore(store_path) if store_path else RelateStore()
    svc = MemoryService(store)
    ids: dict[str, str] = {}

    def remember(key: str, agent: str, **kw) -> str:
        kw.setdefault("session_id", SESSIONS.get(agent))
        res = svc.remember(agent_id=agent, **kw)
        mid = res["memory_id"]
        ids[key] = mid
        return mid

    # -- the two headline conflicts -------------------------------------
    remember(
        "freeze_researcher", "researcher",
        text=TEXTS["freeze_researcher"], kind="fact",
        entities=["Apollo"], subject="Apollo", predicate="launch_freeze",
        value="2026-12-20",
        source_kind="document", source_ref="launch-plan-v3.md",
        source_trust=0.9, confidence=0.9,
    )
    remember(
        "freeze_planner", "planner",
        text=TEXTS["freeze_planner"], kind="fact",
        entities=["Apollo"], subject="Apollo", predicate="launch_freeze",
        value="2026-12-18",
        source_kind="user_message", source_ref="slack:#launch-planning",
        source_trust=0.6, confidence=0.7,
    )
    # reviewer verifies via tool call -> SUPPORTS researcher (trust 1.0)
    svc.log_tool_call(
        agent_id="reviewer", tool="doc_read",
        summary="read launch-plan-v3.md section 4: freeze date",
        session_id=SESSIONS["reviewer"],
        memory_text=TEXTS["freeze_reviewer_support"],
        entities=["Apollo"], subject="Apollo", predicate="launch_freeze",
        value="2026-12-20",
    )
    ids["freeze_reviewer_support"] = svc.store.one(
        "MATCH (m:Memory) WHERE m.text = $t RETURN m.id AS id",
        {"t": TEXTS["freeze_reviewer_support"]})["id"]

    # -- API version conflict --------------------------------------------
    remember(
        "api_coder_old", "coder",
        text=TEXTS["api_coder_old"], kind="fact",
        entities=["Apollo"], subject="Apollo", predicate="api_base_url",
        value="https://api.apollo.dev/v1",
        source_kind="agent_assertion", source_ref="memory:coder-early",
        source_trust=0.5, confidence=0.6,
        session_id=SESSIONS["coder"],
    )
    svc.log_tool_call(
        agent_id="coder", tool="http_get",
        summary="https://api.apollo.dev/v2/health -> 200",
        session_id=SESSIONS["coder_new"],
        memory_text=TEXTS["api_coder_new"],
        entities=["Apollo"], subject="Apollo", predicate="api_base_url",
        value="https://api.apollo.dev/v2",
    )
    ids["api_coder_new"] = svc.store.one(
        "MATCH (m:Memory) WHERE m.text = $t RETURN m.id AS id",
        {"t": TEXTS["api_coder_new"]})["id"]

    # -- supporting memories ----------------------------------------------
    remember("pricing", "planner",
             text=TEXTS["pricing"], kind="fact",
             entities=["Apollo"], subject="Apollo", predicate="pricing_tiers",
             value="Starter,Team,Enterprise",
             source_kind="document", source_ref="pricing-sheet.md",
             source_trust=0.85, confidence=0.85)
    remember("payments_owner", "researcher",
             text=TEXTS["payments_owner"], kind="fact",
             entities=["Apollo", "Payments", "Alice"],
             subject="Payments", predicate="owner", value="Alice",
             source_kind="document", source_ref="team-roster.md",
             source_trust=0.8, confidence=0.9)
    remember("postgres_decision", "coder",
             text=TEXTS["postgres_decision"], kind="decision",
             entities=["Apollo", "Postgres", "Payments"],
             subject="Apollo billing", predicate="database", value="Postgres",
             source_kind="agent_assertion", source_ref="slack:#eng-decisions",
             source_trust=0.7, confidence=0.9,
             session_id=SESSIONS["coder_new"])
    remember("standup_pref", "ops",
             text=TEXTS["standup_pref"], kind="preference",
             entities=["Apollo"], subject="team", predicate="standup_time",
             value="09:30",
             source_kind="user_message", source_ref="slack:#general",
             source_trust=0.6, confidence=0.7)
    remember("beta_event", "researcher",
             text=TEXTS["beta_event"], kind="event",
             entities=["Apollo"], subject="Apollo", predicate="beta_cohort",
             value="40 design partners",
             source_kind="document", source_ref="beta-report.md",
             source_trust=0.8, confidence=0.85)
    remember("launch_event", "planner",
             text=TEXTS["launch_event"], kind="event",
             entities=["Apollo"], subject="Apollo", predicate="public_launch",
             value="2027-01-15",
             source_kind="document", source_ref="launch-plan-v3.md",
             source_trust=0.9, confidence=0.9)
    remember("docs_owner", "reviewer",
             text=TEXTS["docs_owner"], kind="fact",
             entities=["Apollo", "Bob"], subject="Apollo docs", predicate="owner",
             value="Bob",
             source_kind="agent_assertion", source_ref="memory:reviewer",
             source_trust=0.6, confidence=0.7,
             session_id=SESSIONS["reviewer"])

    store.close()
    return {"memory_ids": ids, "sessions": SESSIONS, "texts": TEXTS}


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    info = seed(path)
    print(f"seeded {len(info['memory_ids'])} memories -> {path or 'default store'}")
