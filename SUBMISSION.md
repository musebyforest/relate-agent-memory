# AgentMesh Memory

**Multi-agent shared graph memory with auditable repair chains — built on Relate.**

## Description

AgentMesh Memory lets a *team* of AI agents share one graph-backed memory where
every fact carries full provenance — which agent wrote it, in which session,
from which source or tool call. When agents contradict each other ("launch
freeze is Dec 20" vs "Dec 18"), the conflict is detected automatically at write
time and during audits. Disagreements are never silently overwritten: repairs
are applied as auditable supersession chains — a `Repair` node records the
scoring rationale, a `SUPERSEDES` edge links winner to loser, and the losing
memory stays in the graph, fully traceable.

Retrieval is hybrid: Relate vector-index kNN over deterministic 384-dim
embeddings, bounded graph traversal over provenance edges, and keyword overlap,
fused with Reciprocal Rank Fusion. Exposed three ways: a **FastMCP server**
(10 tools, stdio or streamable HTTP), a **FastAPI + static web demo**, and a
**CLI**.

**What connects to what:** `Agent -[:WROTE]-> Memory`, `Memory -[:ABOUT]-> Entity`,
`Memory -[:SOURCED_FROM]-> Source`, `ToolCall -[:EVIDENCES]-> Memory`,
`Memory -[:CONTRADICTS|SUPPORTS|SUPERSEDES]-> Memory`, `Repair -[:RESOLVES]-> Memory`.

## Built With

- **Relate** (`relate-db`) — embedded graph database: vector index + kNN,
  variable-length Cypher traversals, unique constraints, fulltext index,
  explicit transactions, single-file `.rl` persistence
- Python 3.11+, FastMCP, FastAPI, uvicorn, pytest
- Deterministic local hashing embedder (keyless; optional OpenAI-compatible
  endpoint via env vars)

## Relate capabilities used

Vector similarity index and `db.index.vector.queryNodes` kNN; Cypher variable
-length traversals over typed relationship unions; uniqueness constraints on
all entity ids; fulltext index on memory text; `MERGE`/`SET`/map parameters;
explicit transactions for atomic repairs; single-file `.rl` store committed to
the repo for judges to inspect.

## Third-party tools

None required. Optional: any OpenAI-compatible embeddings API (judge-supplied
key, off by default).

## AI tools disclosure

Developed with AI coding tools (Devin CLI + Muse orchestration) under human
direction; all code executed and verified via the test suite and demo script.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m agentmesh.demo     # CLI demo -> DEMO OK, writes site/trace.json
python -m agentmesh.web      # web demo on :8000
python -m agentmesh.server   # MCP server (stdio); --http PORT for HTTP
pytest -q                    # 12 tests
```

Point any mode at the committed seeded store with `AGENTMESH_DB=data/demo.rl`.

## Demo

The demo seeds a five-agent "Apollo launch" scenario: a researcher and a
planner disagree on the launch freeze date, a coder's tool-verified API v2
claim contradicts an older v1 memory, and a reviewer tool call *supports* the
researcher's date. The demo recalls both disputed answers, audits the
conflicts, applies scored repairs, re-recalls resolved answers, produces an
agent briefing, traces full provenance (including the `Repair` node), and
prints graph stats. `site/index.html` replays every step over a force-directed
graph canvas.

- Repo: https://github.com/musebyforest/relate-agent-memory (topic: `relate`)
- Live demo: https://musebyforest.github.io/relate-agent-memory/ (GitHub Pages,
  static replay of `site/trace.json` with interactive graph canvas)
- Video (116s): `assets/demo.mp4` in the repo —
  https://github.com/musebyforest/relate-agent-memory/blob/main/assets/demo.mp4
- Screenshot: `assets/screenshot.png`
