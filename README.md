# AgentMesh Memory

**Multi-agent shared graph memory with auditable repair chains, built on Relate.**

Single-agent memory tools store isolated facts. AgentMesh lets a *team* of agents
share one graph memory where every fact carries provenance (which agent, which
session, which source/tool call), contradictions between agents are detected
automatically, and repairs are applied as auditable, non-destructive
supersession chains — never silent overwrites.

![Seeded Apollo graph](assets/graph.svg)

**Try it:** [live demo](https://musebyforest.github.io/relate-agent-memory/)
(static replay of the recorded run — graph canvas + step-by-step tool calls) ·
[demo video](assets/demo.mp4) (116s) · `python -m agentmesh.demo` for the live
CLI flow. Web UI screenshot: [assets/screenshot.png](assets/screenshot.png).

## Use case

**Problem.** When several agents (or agent sessions) share a memory, they
disagree: one says the launch freeze is Dec 20, another says Dec 18; one
remembers API v1, a tool call proves v2. Naive memory stores either keep both
contradictions forever or silently overwrite — losing the audit trail of who
claimed what, on whose authority.

**Who benefits.** Teams running multi-agent pipelines (planning + coding +
review agents), long-lived agent fleets that need shared state, and anyone who
needs an auditable record of *why* the shared memory says what it says.

**What connects to what.** `remember()` writes a `Memory` node linked to its
`Agent` (`WROTE`), `Session` (`PRODUCED`), `Source` (`SOURCED_FROM`),
`Entity` nodes (`ABOUT`), and optionally a `ToolCall` (`EVIDENCES`).
Conflicting claims get `CONTRADICTS` edges; agreeing claims from different
sources get `SUPPORTS` edges; `apply_repair()` adds a `SUPERSEDES` edge and a
`Repair` node (`RESOLVES`/`PERFORMED`) — the full chain is walkable via
`trace_provenance()`.

## How it uses Relate

- **Mode:** single-file `.rl` store (`data/demo.rl`, committed; runtime default
  `data/agentmesh.rl`, override with `AGENTMESH_DB`). Chosen because the demo
  and tests must run keyless and hermetically; the whole graph is one file.
- **Graph model:** see the mermaid diagram below and
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full schema.
- **Cypher features used:**
  - `CREATE CONSTRAINT ... REQUIRE ... IS UNIQUE` on all entity ids
  - `CREATE VECTOR INDEX ... OPTIONS {indexConfig: {vector.dimensions, vector.similarity_function}}`
  - `CALL db.index.vector.queryNodes(...)` kNN retrieval
  - Variable-length traversals `[:ABOUT|SUPPORTS|CONTRADICTS|SUPERSEDES*1..hops]`
  - `MERGE`, `SET`, map parameters, `UNWIND` batch writes, `SHOW INDEXES`
  - Explicit transactions (`autocommit=False` + `commit`/`rollback`) for repairs

```mermaid
graph LR
  Agent-->|WROTE|Memory
  Session-->|PRODUCED|Memory
  Agent-->|HAS_SESSION|Session
  Memory-->|ABOUT|Entity
  Memory-->|SOURCED_FROM|Source
  ToolCall-->|EVIDENCES|Memory
  Agent-->|CALLED|ToolCall
  Memory-->|CONTRADICTS|Memory
  Memory-->|SUPPORTS|Memory
  Memory-->|SUPERSEDES|Memory
  Repair-->|RESOLVES|Memory
  Agent-->|PERFORMED|Repair
  Entity-->|RELATED_TO|Entity
```

## Setup and run

Prereqs: Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Three run modes:

**1. CLI demo** (fastest way to see it work):

```bash
python -m agentmesh.demo        # seeds data/demo.rl, runs 8 steps, writes site/trace.json
python -m agentmesh stats --db data/demo.rl
python -m agentmesh audit --db data/demo.rl
```

**2. Web demo** (interactive graph + step replay + live API):

```bash
python -m agentmesh.web         # http://localhost:8000
# or with the seeded store:
AGENTMESH_DB=data/demo.rl python -m agentmesh.web
```

The page auto-detects live mode (`GET /api/stats`) vs. static replay of
`site/trace.json`. `POST /api/reset` reseeds `data/demo.rl`.

**3. MCP server** — exposes all 10 tools to any MCP client:

```bash
python -m agentmesh.server                  # stdio (default)
python -m agentmesh.server --http 8765      # streamable HTTP
```

Claude Code (`.mcp.json` or `claude mcp add`):

```json
{
  "mcpServers": {
    "agentmesh": {
      "command": "python",
      "args": ["-m", "agentmesh.server"],
      "env": { "AGENTMESH_DB": "/abs/path/to/data/agentmesh.rl" }
    }
  }
}
```

Cursor (`~/.cursor/mcp.json`): same JSON shape under `mcpServers`.

Tools: `remember`, `recall`, `trace_provenance`, `audit_conflicts`,
`propose_repair`, `apply_repair`, `agent_briefing`, `log_tool_call`,
`explore_entity`, `graph_stats`.

**Tests:** `pip install -r requirements-dev.txt && pytest -q` (12 tests).

## Where the data lives

- `data/demo.rl` — **committed** seeded store produced by the demo; judges can
  open it directly or point any mode at it via `AGENTMESH_DB`.
- `data/agentmesh.rl` — runtime default, gitignored, created on first write.
- `site/trace.json` — committed structured record of every demo step
  (title, tool, input, output) plus a graph snapshot for the static page.
- `assets/graph.svg` — static SVG render of the seeded graph
  (`python scripts/render_graph.py` regenerates it).

## Hybrid retrieval

`recall()` fuses three signals with Reciprocal Rank Fusion (`1/(60+rank)`):

1. **Vector kNN** — `db.index.vector.queryNodes` over 384-dim embeddings
   (deterministic local hashing embedder; see below).
2. **Graph expansion** — bounded Cypher traversal from the kNN hits along
   `ABOUT|SUPPORTS|CONTRADICTS|SUPERSEDES` (1–2 hops) plus memories sharing
   an `Entity`.
3. **Keyword** — token overlap against stored `tokens` (alphanumeric + CJK
   unigrams/bigrams).

Each result reports `fused_score` plus per-signal scores, provenance (agent,
source kind/trust, session), dispute flags, and supersession links.

## Audit & repair

- `audit_conflicts()` scans for contradiction pairs (same subject+predicate,
  different values), stale memories (`valid_to` past but still `active`),
  orphans (no `SOURCED_FROM`), low-trust-only claims, and near-duplicates —
  returns severity-ranked issues with evidence ids and suggested actions, and
  refreshes `CONTRADICTS` edges.
- `propose_repair(a, b)` scores each memory:
  `0.45·source_trust + 0.25·confidence + 0.20·recency + 0.10·support`
  (support = corroborating `SUPPORTS` edges, capped at 5). No mutation.
- `apply_repair(a, b)` commits inside a transaction: loser → `superseded`
  with `valid_to`, winner → `active`, `SUPERSEDES` edge, `Repair` node with
  `scores_json`, `RESOLVES`/`PERFORMED` edges. The loser is never deleted —
  `trace_provenance()` still walks the full chain.

## Judging-criteria mapping

| Criterion | Where it shows |
|---|---|
| Relate depth (30) | Vector index + `queryNodes` kNN, variable-length typed traversals, unique constraints on 8 properties, fulltext index, explicit transactions, `MERGE`/`SET`/map params, `SHOW INDEXES`, single-file `.rl` persistence |
| Functionality (25) | 10 MCP tools + FastAPI mirror + CLI; write-time conflict/support/dup detection; audit; deterministic repair scoring; provenance tracing; entity exploration; stats |
| Usefulness (20) | Real multi-agent failure mode (contradictory shared memory) solved with provenance + non-destructive repair; works keyless out of the box |
| Documentation (15) | This README, `docs/ARCHITECTURE.md`, `scripts/probe.py` (API surface), committed `trace.json` + `demo.rl` + `graph.svg`, `pytest` suite |
| Creativity (10) | Auditable supersession chains as a graph primitive; write-time contradiction detection; briefing that flags what other agents contributed |

## Optional API key (not required)

Embeddings default to a deterministic local hashing embedder (384 dims,
md5-based signed feature hashing, L2-normalized). To use a remote
OpenAI-compatible embeddings endpoint instead, set:

- `AGENTMESH_EMBED_API_KEY` — judges supply their own; never committed
- `AGENTMESH_EMBED_BASE_URL` (default `https://api.openai.com`)
- `AGENTMESH_EMBED_MODEL` (default `text-embedding-3-small`)
- `AGENTMESH_EMBED_DIMS` (default `384`, must match the vector index)

Everything else runs fully keyless.

## AI-assisted development disclosure

Built with AI coding tools (Devin CLI + Muse orchestration) under human
direction; all code was reviewed, executed, and tested — `pytest -q` and the
demo script are the verification trail.

## Limitations & roadmap

- Single-process embedded store: one writer at a time; the MCP server
  serializes multi-write repairs in transactions. `relate push` to Neo4j/Aura
  is the path to multi-writer deployments.
- Hashing embedder is deterministic but not semantic — remote embedder hook
  exists for production quality.
- Keyword signal is token overlap, not BM25; the fulltext index is created
  and available for a future `SEARCH`-based signal.
- Roadmap: `merge`/`retract` repair actions (enum space reserved), temporal
  validity queries (`valid_from`/`valid_to` already stored), per-agent memory
  namespaces, Neo4j/Aura sync.

## Repo layout

```
agentmesh/       core package (store, embed, memory, server, web, demo, seed)
site/            static demo page + trace.json
scripts/         probe.py, render_graph.py, mcp_smoke.py
tests/           pytest suite (12 tests)
docs/            ARCHITECTURE.md
data/demo.rl     committed seeded store
assets/graph.svg static graph render
```
