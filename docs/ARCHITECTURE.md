# AgentMesh Memory — Architecture

## Overview

AgentMesh Memory is a shared, multi-agent memory layer backed by a single
Relate (`.rl`) graph store. Agents write typed memories with full provenance
(writer agent, session, source, optional tool call), the store detects
contradictions between agents at write time and during audits, and conflicts
are resolved through auditable, non-destructive supersession chains — data is
never deleted or silently overwritten.

## Data model

| Node      | Key properties                                                        | Meaning |
|-----------|-----------------------------------------------------------------------|---------|
| `Agent`   | `id, name, role, created_at`                                          | A team member (human or LLM agent) |
| `Session` | `id, agent_id, started_at, label`                                     | One working session of an agent |
| `Memory`  | `id, text, kind, subject, predicate, value, value_norm, confidence, status, embedding (vector 384), tokens, created_at, valid_from, valid_to, source_trust, duplicate_of` | A stored fact/preference/event/decision/observation |
| `Entity`  | `id, name, norm_name, type`                                           | A thing memories are about (project, person, topic, system) |
| `Source`  | `id, kind, ref, trust, created_at`                                    | Provenance of a memory (document, user_message, tool_call, web, agent_assertion) |
| `ToolCall`| `id, agent_id, session_id, tool, summary, created_at`                 | A tool invocation that produced evidence |
| `Repair`  | `id, action, rationale, winner_id, loser_id, scores_json, actor_agent_id, created_at` | An auditable repair decision |

### Relationships

| Type           | Direction / meaning |
|----------------|---------------------|
| `HAS_SESSION`  | `Agent -> Session` |
| `WROTE`        | `Agent -> Memory` |
| `PRODUCED`     | `Session -> Memory` |
| `ABOUT`        | `Memory -> Entity` |
| `SOURCED_FROM` | `Memory -> Source` |
| `CALLED`       | `Agent -> ToolCall` |
| `EVIDENCES`    | `ToolCall -> Memory` |
| `CONTRADICTS`  | `Memory -> Memory` (with `detected_at`, `reason`), symmetric pair |
| `SUPPORTS`     | `Memory -> Memory`, symmetric, same claim from different sources |
| `SUPERSEDES`   | `Memory(winner) -> Memory(loser)` with `at`, `repair_id` |
| `RESOLVES`     | `Repair -> Memory` (both parties) |
| `PERFORMED`    | `Agent -> Repair` |
| `RELATED_TO`   | `Entity -> Entity` with `weight` (co-mention count) |

## Constraints and indexes

- `IS UNIQUE` constraints on `id` for all seven labels, plus `norm_name` on
  `Entity` (deterministic entity dedup).
- `VECTOR INDEX mem_vec` on `Memory.embedding` — 384 dims, cosine — created
  via `CREATE VECTOR INDEX ... OPTIONS {indexConfig: {...}}` and queried with
  `CALL db.index.vector.queryNodes('mem_vec', k, $q)`.
- `FULLTEXT INDEX mem_text_ft` on `Memory.text` (available for `SEARCH`).

## Retrieval: hybrid recall + RRF

`recall(query, top_k, hops)` computes three ranked signals:

1. **Vector kNN** — `db.index.vector.queryNodes` over the 384-dim hashing
   embeddings, top 20.
2. **Graph expansion** — variable-length Cypher traversal
   `MATCH p=(h:Memory)-[:ABOUT|SUPPORTS|CONTRADICTS|SUPERSEDES*1..hops]-(m:Memory)`
   from the kNN hits, plus a second hop through shared `Entity` nodes
   (`(h)-[:ABOUT]->(e)<-[:ABOUT]-(m)`). Candidates are ranked by shortest
   path distance.
3. **Keyword** — token overlap between the query and each memory's stored
   `tokens` list (alphanumeric + CJK unigrams/bigrams).

The three rankings are fused with Reciprocal Rank Fusion
(`score = Σ 1/(60 + rank)`), and each result reports its per-signal scores.
Superseded memories are excluded by default; disputed memories are returned
with their `CONTRADICTS` neighbor ids.

## Repair scoring

`propose_repair(a, b)` computes, for each memory:

```
score = 0.45 * source_trust + 0.25 * confidence
      + 0.20 * recency + 0.10 * support_norm
```

- `recency = exp(-age_days / 180)` — exponential decay, half-life ~125 days.
- `support_norm = min(supports_count, 5) / 5`.

`apply_repair` recomputes the proposal, then inside a transaction
(`autocommit=False` + `commit`/`rollback`): loser → `status='superseded'`,
`valid_to=now`; winner → `status='active'`; creates the `SUPERSEDES` edge,
a `Repair` node carrying `scores_json`, `RESOLVES` edges to both memories,
and a `PERFORMED` edge from the actor agent. Nothing is deleted — the loser
remains fully queryable via `trace_provenance`.

## Write-time checks

`remember()` runs three checks after insert:

- **Contradiction** — an active/disputed memory with the same
  `subject`+`predicate` but a different normalized `value` → bidirectional
  `CONTRADICTS` edges (`reason='write_time_value_conflict'`), both memories
  marked `disputed`, conflict info returned.
- **Support** — same `subject`+`predicate`+`value` from a different `Source`
  → `SUPPORTS` edges.
- **Near-duplicate** — cosine similarity > 0.92 with a same-subject memory →
  `duplicate_of` pointer on the new memory.

`audit_conflicts()` re-scans the whole graph for the same contradiction
classes plus stale (`valid_to` past, still active), orphan (no `SOURCED_FROM`),
low-trust-only (`source_trust < 0.4`, no `SUPPORTS`), and near-duplicate
issues, refreshing `CONTRADICTS` edges and returning a severity-ranked list.

## Concurrency

Relate is an embedded single-file store: one writer at a time. The MCP server
holds one connection per process and all multi-write operations
(`apply_repair`) run inside explicit transactions; single-statement writes
auto-commit. For multi-process deployments, put a lock in front of the store
or move to `relate push` → Neo4j/Aura (see roadmap).

## Embeddings

Default: deterministic local hashing embedder — 384 dims, TF-weighted signed
feature hashing via `hashlib.md5` (never Python's salted `hash()`), L2
normalized, CJK-aware tokenizer. Identical text → identical vector on every
machine, so the committed `data/demo.rl` is reproducible.

Optional remote embedder: set `AGENTMESH_EMBED_API_KEY` (plus optional
`AGENTMESH_EMBED_BASE_URL`, `AGENTMESH_EMBED_MODEL`, `AGENTMESH_EMBED_DIMS`)
to use any OpenAI-compatible embeddings endpoint. Not required.

## Extension points

- `agentmesh/embed.py` — swap in any embedder; the vector index dimension is
  fixed at 384 (rebuild the store to change).
- `agentmesh/memory.py` — add repair actions (`merge`, `retract` are already
  in the `Repair.action` enum space).
- `agentmesh/server.py` — every service method is already an MCP tool;
  FastMCP middleware can add auth/rate-limiting.
- `relate push` can migrate the `.rl` store to Neo4j or Aura for
  multi-writer deployments.
