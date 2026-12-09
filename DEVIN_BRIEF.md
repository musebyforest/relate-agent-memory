# Devin Brief — Relate Hackathon Project Build

You are building a complete hackathon submission in this directory (`~/workspace/relate-hackathon/repo`). Work autonomously, run everything you build, fix failures, and commit to local git when done. Do NOT push (no credentials). Do NOT use any API keys; the project must run keyless by default.

## Context

Relate by Neo4j Hackathon (Devpost). Judging: Relate depth 30, Functionality/completeness 25, Usefulness 20, Documentation/reproducibility 15, Creativity 10. Submission needs: public GitHub repo tagged `relate`, README with setup, a persistent Relate store judges can inspect, working code with Relate actually running, demo.

## Product

**AgentMesh Memory** — multi-agent shared graph memory with auditable repair chains, exposed as an MCP server, built on Relate (Neo4j's embedded graph DB).

Pitch: single-agent memory tools store facts; AgentMesh lets a *team* of agents share one graph memory where every fact carries provenance (which agent, which session, which source/tool call), contradictions between agents are detected automatically, and repairs are applied as auditable, non-destructive supersession chains — never silent overwrites.

## Relate facts (verified from official docs, relatedb.ai/llms.txt)

- Python: `pip install relate-db`, `import relate`, `relate.connect(":memory:")` or a path: directory or single `.rl` file. sqlite3-style cursors; rows are Records (dicts with attribute access); cursor conveniences `data()`, `single()`, etc.
- Vector: `vector([0.1,0.2], 2, FLOAT32)` first-class values. `CREATE VECTOR INDEX name FOR (a:Label) ON (a.embedding) OPTIONS {indexConfig: {\`vector.dimensions\`: 384, \`vector.similarity_function\`: 'cosine'}}`. kNN: `CALL db.index.vector.queryNodes('name', k, $queryVector) YIELD node, score`. Cypher 25 SEARCH clause also exists. Functions: `vector.cosineSimilarity` etc. Fulltext: `CREATE FULLTEXT INDEX ...` + SEARCH.
- Cypher: openCypher + Cypher 25. Schema DDL incl. constraints. Transactions: auto-commit default, explicit begin/commit available.
- A venv already exists at `~/workspace/relate-hackathon/.venv` with pip installing relate-db + fastmcp (may still be finishing). Use that venv's python: `~/workspace/relate-hackathon/.venv/bin/python`. If imports fail, install with that venv's pip (network is slow; use `~/.local/bin/uv pip install --python <venv python>` as alternative). Add fastapi + uvicorn + pytest.

FIRST STEP: write and run a probe script to empirically confirm the Python API: connect to a `.rl` file, CREATE node with params, set a vector property (try param list and inline `vector(...)`), CREATE VECTOR INDEX, queryNodes kNN, unique constraint syntax, read rows back, reopen file and verify persistence. Adapt the design to what actually works; if vector index syntax differs, fall back to `vector.cosineSimilarity` brute force in Cypher (still Relate-native) and note it in README. Delete the probe before committing (or keep under scripts/probe.py — keep it, it documents the API surface).

## Graph model

Nodes:
- `Agent {id, name, role, created_at}`
- `Session {id, agent_id, started_at, label}`
- `Memory {id, text, kind (fact|preference|event|decision|observation), subject, predicate, value, confidence, status (active|superseded|disputed), embedding (vector 384), tokens (list, for keyword scoring), created_at, valid_from, valid_to, source_trust}`
- `Entity {id, name, type (project|person|topic|system|other)}`
- `Source {id, kind (tool_call|user_message|document|agent_assertion|web), ref, trust, created_at}`
- `ToolCall {id, agent_id, session_id, tool, summary, created_at}`
- `Repair {id, action (supersede|merge|retract), rationale, winner_id, loser_id, scores_json, actor_agent_id, created_at}`

Relationships:
- `(Agent)-[:HAS_SESSION]->(Session)`
- `(Agent)-[:WROTE]->(Memory)`, `(Session)-[:PRODUCED]->(Memory)`
- `(Memory)-[:ABOUT]->(Entity)`
- `(Memory)-[:SOURCED_FROM]->(Source)`, `(ToolCall)-[:EVIDENCES]->(Memory)`, `(Agent)-[:CALLED]->(ToolCall)`
- `(Memory)-[:CONTRADICTS]->(Memory)` (created by audit/write-time check, with detected_at, reason)
- `(Memory)-[:SUPPORTS]->(Memory)` (same subject+predicate+value from different source)
- `(Memory)-[:SUPERSEDES]->(Memory)` (winner -> loser after repair)
- `(Repair)-[:RESOLVES]->(Memory)` (to both parties), `(Agent)-[:PERFORMED]->(Repair)`
- `(Entity)-[:RELATED_TO]->(Entity)` (co-mentioned in a memory, weight++)

Constraints: unique ids on Agent/Session/Memory/Entity/Source/ToolCall/Repair. Vector index on Memory.embedding (384, cosine).

## Embeddings (keyless, deterministic)

Local hashing embedder, 384 dims: lowercase tokenize (alphanumeric tokens + CJK single chars and bigrams), TF-weighted signed hashing via hashlib.md5 (never Python hash()), L2-normalized. Same text -> same vector across runs/machines. Optional pluggable remote embedder: if env `AGENTMESH_EMBED_API_KEY` set, use OpenAI-compatible embeddings endpoint (`AGENTMESH_EMBED_BASE_URL`, `AGENTMESH_EMBED_MODEL`, `AGENTMESH_EMBED_DIMS`); default local. Document in README (judges supply own key; not required).

## Core library (`agentmesh/` package)

- `store.py` — RelateStore: open/create `.rl` file (default `data/agentmesh.rl`, env `AGENTMESH_DB`), schema init (constraints + vector index, idempotent), execute helpers returning plain dicts, close/checkpoint handling.
- `embed.py` — embedder (local + optional remote).
- `memory.py` — MemoryService implementing all operations below with plain-dict returns (JSON-serializable).
- `server.py` — FastMCP MCP server exposing the tools; stdio default, `--http PORT` for streamable HTTP. Runnable: `python -m agentmesh.server`.
- `web.py` — FastAPI demo app: JSON endpoints mirroring tools + serves `site/` UI. Runnable: `python -m agentmesh.web` (uvicorn, port 8000).
- `demo.py` — CLI demo (below). Runnable: `python -m agentmesh.demo`.
- `seed.py` — deterministic seed scenario builder used by demo/tests/web first-run.
- `__main__.py` — subcommands: demo, serve-mcp, serve-web, seed, audit, stats.

### Operations (MCP tools + service methods)

1. `remember(agent_id, text, kind="fact", session_id=None, entities=[], subject=None, predicate=None, value=None, source_kind="agent_assertion", source_ref="", source_trust=0.6, confidence=0.8, tool_call_id=None)` -> creates Agent/Session/Source/Entities as needed, Memory + edges; write-time checks: (a) same subject+predicate, different normalized value, both active -> create CONTRADICTS edge, mark both `disputed`, return conflict info; (b) same subject+predicate+value -> SUPPORTS edge; (c) near-duplicate (cosine>0.92, same subject) -> flag duplicate_of. Returns memory_id + any conflicts found.
2. `recall(query, agent_id=None, top_k=8, hops=2, include_disputed=True)` -> hybrid retrieval: (1) vector kNN top 20 via Relate; (2) graph expansion 1..hops from hits via ABOUT/SUPPORTS/CONTRADICTS/SUPERSEDES to sibling memories + entity-name matches; (3) keyword overlap score from stored tokens. Fuse with Reciprocal Rank Fusion. Each result: memory fields, fused score + per-signal scores, provenance summary (agent, source kind/trust, session), disputed flag + contradicting ids, superseded_by if any. Superseded memories excluded unless include_superseded.
3. `trace_provenance(memory_id)` -> full chain: Memory <- WROTE Agent, PRODUCED Session, SOURCED_FROM Source, EVIDENCES ToolCalls, ABOUT Entities, supersession chain (walk SUPERSEDES both directions), repairs touching it, supports/contradicts neighbors. Return as nested dict + a human-readable `chain_text` lines list.
4. `audit_conflicts()` -> scans active memories: contradiction pairs (subject+predicate, differing values), stale (valid_to < now but status active), orphan (no SOURCED_FROM), low-trust-only (source_trust<0.4 and no SUPPORTS), near-duplicates. Creates/refreshes CONTRADICTS edges. Returns ranked issues list with severity + evidence ids + suggested action.
5. `propose_repair(memory_id_a, memory_id_b)` -> deterministic scoring: score = 0.45*source_trust + 0.25*confidence + 0.20*recency_norm + 0.10*support_norm (supports count capped). Returns winner/loser, both scores with component breakdown, rationale text. No mutation.
6. `apply_repair(memory_id_a, memory_id_b, actor_agent_id="auditor", rationale=None)` -> recompute proposal, apply: loser status=superseded, valid_to=now; winner status=active; SUPERSEDES edge; Repair node + RESOLVES edges + PERFORMED; remove disputed flags. Returns repair record. Never deletes data.
7. `agent_briefing(agent_id, topic=None, top_k=10)` -> what the shared graph knows relevant to topic (recall) PLUS: facts written by *other* agents flagged as shared-in, open disputes touching the topic, and a compact `briefing_text`. This is the multi-agent sharing showcase.
8. `log_tool_call(agent_id, tool, summary, session_id=None, memory_text=None, ...)` -> creates ToolCall (+CALLED edge); if memory_text given, also remember()s it with source_kind=tool_call, trust 0.95, linked via EVIDENCES.
9. `explore_entity(name, depth=2)` -> entity neighborhood: memories about it, related entities, agents who wrote about it, disputes. Traversal in Cypher.
10. `graph_stats()` -> counts per label/rel type, active/disputed/superseded memory counts, store path + file size, index list.

All timestamps: ISO-8601 UTC strings. IDs: uuid4 hex (seed uses fixed ids for determinism in demo assertions).

## Demo scenario (seed.py, deterministic)

Team building "Apollo" product launch:
- `researcher` agent: memory "Apollo launch freeze is December 20, 2026" (subject=Apollo, predicate=launch_freeze, value=2026-12-20, source=document ref="launch-plan-v3.md", trust 0.9)
- `planner` agent: "Apollo launch freeze is December 18, 2026" (same subject/predicate, value 2026-12-18, source=user_message, trust 0.6) -> conflict
- `coder` agent: tool call `http_get https://api.apollo.dev/v2/health -> 200` logged via log_tool_call with memory "Apollo API base URL is https://api.apollo.dev/v2" (predicate=api_base_url, trust 0.95)
- `coder` older memory (earlier session): "Apollo API base URL is https://api.apollo.dev/v1" (agent_assertion, trust 0.5) -> conflict
- `reviewer` agent: tool call verifying freeze date from launch plan -> SUPPORTS researcher's Dec 20 (trust 1.0)
- plus 6-8 supporting memories: pricing tier, owner of payments module (person entity), decision "use Postgres for billing", preference "standup at 09:30", event "beta cohort onboarded", etc., with entities Apollo/Payments/Postgres/Alice etc. so graph traversal has substance.

`demo.py` flow (numbered steps, prints evidence, asserts outcomes, exits non-zero on failure):
1. Seed store at `data/demo.rl` (fresh).
2. recall("When is the Apollo launch freeze and which API version should I use?") -> shows both disputed answers with provenance + dispute flags.
3. audit_conflicts() -> finds >=2 contradiction issues.
4. propose_repair + apply_repair for both conflicts (actor=reviewer/auditor).
5. recall again -> single resolved answers, superseded excluded, winner provenance shown.
6. agent_briefing("ops", "Apollo launch") -> new agent gets resolved facts + notes what was repaired.
7. trace_provenance(winner freeze memory) -> prints full chain incl. Repair node.
8. graph_stats summary. Print "DEMO OK" at end.
Also write `site/trace.json`: structured record of every step (title, tool, input, output) for the static demo page, generated from the real run.

## Web demo (`site/` static + FastAPI live)

- `site/index.html` (+ inline CSS/JS, NO external CDN — must work offline): header with pitch; interactive graph canvas (hand-rolled force layout in JS from trace.json graph snapshot: nodes colored by label, click node -> details panel); step-by-step replay of trace.json (prev/next, auto-play) showing tool inputs/outputs; audit panel listing conflicts and repairs; "run it live" instructions. Also render a static SVG snapshot fallback if JS disabled? Keep simple: JS required note.
- FastAPI `web.py` serves site/ and live endpoints POST /api/remember, /api/recall, /api/audit, /api/repair/apply, GET /api/stats, GET /api/graph (nodes+edges JSON for canvas), POST /api/reset (reseed). The page detects live mode (fetch /api/stats ok) vs static replay mode.

## Tests (`tests/`, pytest)

Cover: remember+recall roundtrip; conflict detection on write; audit finds seeded conflicts; propose/apply repair supersedes loser and preserves provenance; briefing surfaces other agents' facts; trace_provenance chain completeness; hybrid recall ranks entity-linked memory above unrelated; persistence (close/reopen .rl file, data intact); MCP server lists all 10 tools (use FastMCP in-memory client if available, else import server module and inspect registered tools). All tests must pass: `pytest -q`.

## Repo files

- `README.md` — follow Devpost template: title + one-line pitch; Use case (problem, who benefits, what connects to what); How it uses Relate (mode: single-file `.rl` + why; graph model with mermaid diagram; Cypher features used: vector index, kNN, traversal, constraints, transactions); Setup and run (prereqs Python 3.11+, pip install -r requirements.txt, three run modes: CLI demo / web demo / MCP server with Claude Code + Cursor config snippets); Where the data lives (`data/demo.rl` committed seed store, runtime default `data/agentmesh.rl`); Hybrid retrieval explanation; Audit & repair explanation; Judging-criteria mapping table; Optional API key section (provider/model/env var, judges supply own, not required); AI-assisted development disclosure (built with AI coding tools: Devin CLI + Muse orchestration, human-directed; all code reviewed and tested); Limitations & roadmap (single-process Relate store, hashing embedder default, Neo4j/Aura push as future work via relate push).
- `SUBMISSION.md` — Devpost submission copy: project title, tagline, full description (what it does, why useful, what connects to what), Built With list, Relate capabilities used statement, third-party tools, AI tools disclosure, setup summary, demo instructions, repo link placeholder `https://github.com/musebyforest/relate-agent-memory`, demo link placeholder (GitHub Pages), video note.
- `LICENSE` MIT (copyright musebyforest contributors 2026).
- `requirements.txt` (relate-db, fastmcp, fastapi, uvicorn; pinned minimums), `requirements-dev.txt` (pytest), `pyproject.toml` (project metadata, package config), `.gitignore` (venv, pycache, data/*.rl EXCEPT data/demo.rl — use negation; trace.json committed).
- `scripts/render_graph.py` -> writes `assets/graph.svg` (static SVG of seeded graph, deterministic layout by label columns) for README embedding.
- `docs/ARCHITECTURE.md` — deeper design: data model table, retrieval fusion math, repair scoring, concurrency note (Relate single-writer + transactions; MCP server serializes writes with a lock), extension points.
- Commit `data/demo.rl` (seeded, after demo run) and `site/trace.json` and `assets/graph.svg`.

## Acceptance (run all, fix until green)

1. `python -m agentmesh.demo` -> DEMO OK, trace.json written.
2. `pytest -q` -> all pass.
3. MCP: start server stdio, list tools = 10, call remember/recall/audit via a small client script `scripts/mcp_smoke.py` (committed) printing results.
4. Web: start uvicorn, curl /api/stats and /api/recall return sane JSON; kill server.
5. `git init`, add all, commit with message "AgentMesh Memory: multi-agent shared graph memory with auditable repair chains on Relate". Configure git user name "musebyforest" email "yangguo1519@gmail.com" locally.
6. Final message: summarize files created, test/demo outputs (key lines), any deviations from spec and why.

Quality bar: this is judged on Relate depth + completeness. Prefer real Cypher (vector index kNN + traversal in Cypher, constraints) over Python-side loops wherever Relate can do it. No placeholder/stub functions. No secrets anywhere. English code/comments/README (judges are English-speaking); keep prose crisp and specific, no marketing fluff, no invented benchmarks.
