"""FastAPI demo app: JSON API mirroring the MCP tools + static site/ UI.

Run: python -m agentmesh.web   (uvicorn on :8000)
Env: AGENTMESH_DB to point at a different .rl store.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .memory import MemoryService
from .seed import seed as seed_store
from .store import RelateStore

SITE_DIR = Path(__file__).resolve().parent.parent / "site"

app = FastAPI(title="AgentMesh Memory", version="0.1.0")

_store: RelateStore | None = None
_svc: MemoryService | None = None


def get_service() -> MemoryService:
    global _store, _svc
    if _svc is None:
        path = os.environ.get("AGENTMESH_DB")
        _store = RelateStore(path) if path else RelateStore()
        _svc = MemoryService(_store)
    return _svc


class RememberIn(BaseModel):
    agent_id: str
    text: str
    kind: str = "fact"
    session_id: str | None = None
    entities: list[str] = []
    subject: str | None = None
    predicate: str | None = None
    value: str | None = None
    source_kind: str = "agent_assertion"
    source_ref: str = ""
    source_trust: float = 0.6
    confidence: float = 0.8
    tool_call_id: str | None = None


class RecallIn(BaseModel):
    query: str
    agent_id: str | None = None
    top_k: int = 8
    hops: int = 2
    include_disputed: bool = True


class RepairIn(BaseModel):
    memory_id_a: str
    memory_id_b: str
    actor_agent_id: str = "auditor"
    rationale: str | None = None


class AuditIn(BaseModel):
    pass


@app.get("/api/stats")
def api_stats():
    return get_service().graph_stats()


@app.post("/api/remember")
def api_remember(body: RememberIn):
    return get_service().remember(**body.model_dump())


@app.post("/api/recall")
def api_recall(body: RecallIn):
    return get_service().recall(**body.model_dump())


@app.post("/api/audit")
def api_audit(body: AuditIn | None = None):
    return get_service().audit_conflicts()


@app.post("/api/repair/propose")
def api_repair_propose(body: RepairIn):
    return get_service().propose_repair(body.memory_id_a, body.memory_id_b)


@app.post("/api/repair/apply")
def api_repair_apply(body: RepairIn):
    return get_service().apply_repair(
        body.memory_id_a, body.memory_id_b,
        actor_agent_id=body.actor_agent_id, rationale=body.rationale)


@app.post("/api/briefing")
def api_briefing(agent_id: str, topic: str | None = None, top_k: int = 10):
    return get_service().agent_briefing(agent_id, topic=topic, top_k=top_k)


@app.post("/api/tool_call")
def api_tool_call(agent_id: str, tool: str, summary: str,
                  session_id: str | None = None,
                  memory_text: str | None = None):
    return get_service().log_tool_call(agent_id, tool, summary,
                                       session_id=session_id,
                                       memory_text=memory_text)


@app.get("/api/graph")
def api_graph():
    """Nodes + edges for the demo canvas."""
    svc = get_service()
    raw_nodes = svc.store.execute(
        "MATCH (n) RETURN n.id AS key, labels(n) AS labels, properties(n) AS props")
    nodes = []
    for n in raw_nodes:
        props = dict(n.get("props") or {})
        props.pop("embedding", None)
        props.pop("tokens", None)
        nodes.append({
            "key": n["key"],
            "label": (n.get("labels") or ["?"])[0],
            "props": props,
        })
    edges = svc.store.execute(
        "MATCH (a)-[r]->(b) RETURN a.id AS source, b.id AS target, "
        "type(r) AS type")
    return {"nodes": nodes, "edges": edges}


@app.post("/api/reset")
def api_reset():
    global _store, _svc
    try:
        if _store:
            _store.close()
    except Exception:
        pass
    path = os.environ.get("AGENTMESH_DB", "data/demo.rl")
    if os.path.exists(path):
        os.remove(path)
    seed_store(path)
    _store = RelateStore(path)
    _svc = MemoryService(_store)
    return {"ok": True, "store": path}


@app.get("/")
def index():
    f = SITE_DIR / "index.html"
    if f.exists():
        return FileResponse(f)
    raise HTTPException(404, "site/index.html missing")


if SITE_DIR.exists():
    app.mount("/static", StaticFiles(directory=SITE_DIR), name="static")


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
