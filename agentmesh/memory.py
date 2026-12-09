"""MemoryService: all AgentMesh Memory operations on top of RelateStore.

Every public method returns plain JSON-serializable dicts/lists.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone

from .embed import Embedder, cosine, tokenize
from .store import RelateStore

RRF_K = 60
NEAR_DUP_COSINE = 0.92


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uid() -> str:
    return uuid.uuid4().hex


def _norm_text(s: str) -> str:
    return " ".join((s or "").lower().split())


def _entity_id(name: str) -> str:
    return "ent_" + hashlib.md5(_norm_text(name).encode()).hexdigest()[:12]


def _memory_props(row: dict) -> dict:
    """Strip internal/large fields from a memory row for API output."""
    keep = [
        "id", "text", "kind", "subject", "predicate", "value", "confidence",
        "status", "created_at", "valid_from", "valid_to", "source_trust",
        "duplicate_of",
    ]
    out = {k: row.get(k) for k in keep if row.get(k) is not None}
    return out


class MemoryService:
    def __init__(self, store: RelateStore, embedder: Embedder | None = None) -> None:
        self.store = store
        self.embedder = embedder or Embedder()

    # -- low-level ensure helpers ----------------------------------------

    def ensure_agent(self, agent_id: str, name: str | None = None,
                     role: str = "agent") -> None:
        self.store.execute(
            "MERGE (a:Agent {id: $id}) "
            "ON CREATE SET a.name = $name, a.role = $role, a.created_at = $ts "
            "ON MATCH SET a.name = coalesce(a.name, $name)",
            {"id": agent_id, "name": name or agent_id, "role": role, "ts": _now()},
        )

    def ensure_entity(self, name: str, etype: str = "other") -> str:
        eid = _entity_id(name)
        self.store.execute(
            "MERGE (e:Entity {id: $id}) "
            "ON CREATE SET e.name = $name, e.norm_name = $norm, e.type = $type",
            {"id": eid, "name": name, "norm": _norm_text(name), "type": etype},
        )
        return eid

    def _ensure_session(self, session_id: str, agent_id: str, label: str = "") -> None:
        self.ensure_agent(agent_id)
        self.store.execute(
            "MERGE (s:Session {id: $id}) "
            "ON CREATE SET s.agent_id = $agent, s.started_at = $ts, s.label = $label",
            {"id": session_id, "agent": agent_id, "ts": _now(), "label": label},
        )
        self.store.execute(
            "MATCH (a:Agent {id: $agent}), (s:Session {id: $sid}) "
            "MERGE (a)-[:HAS_SESSION]->(s)",
            {"agent": agent_id, "sid": session_id},
        )

    # -- 1. remember ------------------------------------------------------

    def remember(self, agent_id: str, text: str, kind: str = "fact",
                 session_id: str | None = None, entities: list[str] | None = None,
                 subject: str | None = None, predicate: str | None = None,
                 value: str | None = None,
                 source_kind: str = "agent_assertion", source_ref: str = "",
                 source_trust: float = 0.6, confidence: float = 0.8,
                 tool_call_id: str | None = None) -> dict:
        self.ensure_agent(agent_id)
        if session_id:
            self._ensure_session(session_id, agent_id)

        mem_id = _uid()
        vec = self.embedder.embed(text)
        tokens = sorted(set(tokenize(text)))
        ts = _now()
        subj = _norm_text(subject) if subject else None
        pred = _norm_text(predicate) if predicate else None
        val_norm = _norm_text(value) if value else None

        source_id = _uid()
        self.store.execute(
            "CREATE (s:Source {id: $id, kind: $kind, ref: $ref, trust: $trust, created_at: $ts})",
            {"id": source_id, "kind": source_kind, "ref": source_ref,
             "trust": source_trust, "ts": ts},
        )

        self.store.execute(
            "CREATE (m:Memory {id: $id, text: $text, kind: $kind, subject: $subject, "
            "predicate: $predicate, value: $value, value_norm: $valuen, "
            "confidence: $conf, status: 'active', embedding: vector($vec, 384, FLOAT32), "
            "tokens: $tokens, created_at: $ts, valid_from: $ts, source_trust: $trust})",
            {"id": mem_id, "text": text, "kind": kind, "subject": subj,
             "predicate": pred, "value": value, "valuen": val_norm,
             "conf": confidence, "vec": vec, "tokens": tokens, "ts": ts,
             "trust": source_trust},
        )
        self.store.execute(
            "MATCH (a:Agent {id: $agent}), (m:Memory {id: $mid}) CREATE (a)-[:WROTE]->(m)",
            {"agent": agent_id, "mid": mem_id},
        )
        if session_id:
            self.store.execute(
                "MATCH (s:Session {id: $sid}), (m:Memory {id: $mid}) CREATE (s)-[:PRODUCED]->(m)",
                {"sid": session_id, "mid": mem_id},
            )
        self.store.execute(
            "MATCH (m:Memory {id: $mid}), (s:Source {id: $sid}) "
            "CREATE (m)-[:SOURCED_FROM]->(s)",
            {"mid": mem_id, "sid": source_id},
        )
        if tool_call_id:
            self.store.execute(
                "MATCH (t:ToolCall {id: $tid}), (m:Memory {id: $mid}) "
                "CREATE (t)-[:EVIDENCES]->(m)",
                {"tid": tool_call_id, "mid": mem_id},
            )

        entity_ids = []
        for name in entities or []:
            eid = self.ensure_entity(name)
            entity_ids.append(eid)
            self.store.execute(
                "MATCH (m:Memory {id: $mid}), (e:Entity {id: $eid}) CREATE (m)-[:ABOUT]->(e)",
                {"mid": mem_id, "eid": eid},
            )
        # co-mentioned entities get RELATED_TO weight
        for i in range(len(entity_ids)):
            for j in range(i + 1, len(entity_ids)):
                self.store.execute(
                    "MATCH (a:Entity {id: $x}), (b:Entity {id: $y}) "
                    "MERGE (a)-[r:RELATED_TO]->(b) ON CREATE SET r.weight = 1 "
                    "ON MATCH SET r.weight = r.weight + 1",
                    {"x": entity_ids[i], "y": entity_ids[j]},
                )

        conflicts = self._write_time_checks(mem_id, subj, pred, val_norm, source_id, ts, vec)
        result = {"memory_id": mem_id, "status": "stored", "conflicts": conflicts}
        if conflicts:
            result["status"] = "conflict_detected"
        return result

    def _write_time_checks(self, mem_id: str, subject, predicate, value_norm,
                           source_id: str, ts: str, vec) -> list[dict]:
        conflicts: list[dict] = []
        if subject and predicate:
            rows = self.store.execute(
                "MATCH (m:Memory) WHERE m.subject = $s AND m.predicate = $p "
                "AND m.status IN ['active', 'disputed'] AND m.id <> $id "
                "RETURN m.id AS id, m.value_norm AS v, m.status AS status, "
                "m.source_trust AS trust",
                {"s": subject, "p": predicate, "id": mem_id},
            )
            for r in rows:
                other_id = r["id"]
                if r.get("v") == value_norm:
                    # same claim from a different source -> SUPPORTS
                    other_src = self.store.one(
                        "MATCH (m:Memory {id: $id})-[:SOURCED_FROM]->(s:Source) "
                        "RETURN s.id AS sid", {"id": other_id})
                    if other_src and other_src["sid"] != source_id:
                        self.store.execute(
                            "MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) "
                            "MERGE (a)-[:SUPPORTS]->(b)",
                            {"a": mem_id, "b": other_id},
                        )
                        self.store.execute(
                            "MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) "
                            "MERGE (b)-[:SUPPORTS]->(a)",
                            {"a": mem_id, "b": other_id},
                        )
                else:
                    # differing value for same subject+predicate -> CONTRADICTS
                    self.store.execute(
                        "MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) "
                        "MERGE (a)-[r:CONTRADICTS]->(b) "
                        "ON CREATE SET r.detected_at = $ts, r.reason = 'write_time_value_conflict'",
                        {"a": mem_id, "b": other_id, "ts": ts},
                    )
                    self.store.execute(
                        "MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) "
                        "MERGE (b)-[r:CONTRADICTS]->(a) "
                        "ON CREATE SET r.detected_at = $ts, r.reason = 'write_time_value_conflict'",
                        {"a": mem_id, "b": other_id, "ts": ts},
                    )
                    self.store.execute(
                        "MATCH (m:Memory) WHERE m.id IN [$a, $b] AND m.status = 'active' "
                        "SET m.status = 'disputed'",
                        {"a": mem_id, "b": other_id},
                    )
                    conflicts.append({
                        "type": "contradiction", "other_id": other_id,
                        "subject": subject, "predicate": predicate,
                        "your_value": value_norm, "other_value": r.get("v"),
                    })
        # near-duplicate: same subject, cosine > threshold
        dup = self._find_near_duplicate(mem_id, subject, vec)
        if dup:
            self.store.execute(
                "MATCH (m:Memory {id: $id}) SET m.duplicate_of = $dup",
                {"id": mem_id, "dup": dup["id"]},
            )
            conflicts.append({"type": "near_duplicate", "duplicate_of": dup["id"],
                              "cosine": dup["cosine"]})
        return conflicts

    def _find_near_duplicate(self, mem_id: str, subject, vec) -> dict | None:
        if not subject:
            return None
        rows = self.store.execute(
            "MATCH (m:Memory) WHERE m.subject = $s AND m.id <> $id "
            "AND m.status IN ['active', 'disputed'] RETURN m.id AS id, m.embedding AS emb",
            {"s": subject, "id": mem_id},
        )
        best = None
        for r in rows:
            c = cosine(vec, r["emb"])
            if c > NEAR_DUP_COSINE and (best is None or c > best["cosine"]):
                best = {"id": r["id"], "cosine": round(c, 4)}
        return best

    # -- 2. recall --------------------------------------------------------

    def recall(self, query: str, agent_id: str | None = None, top_k: int = 8,
               hops: int = 2, include_disputed: bool = True,
               include_superseded: bool = False) -> dict:
        qvec = self.embedder.embed(query)
        qtokens = set(tokenize(query))

        # signal 1: vector kNN via Relate vector index
        vec_rows = self.store.execute(
            "CALL db.index.vector.queryNodes('mem_vec', 20, $q) "
            "YIELD node, score RETURN node.id AS id, score AS score",
            {"q": qvec},
        )
        vec_rank = {r["id"]: i for i, r in enumerate(vec_rows)}
        vec_score = {r["id"]: float(r["score"]) for r in vec_rows}

        # signal 2: graph expansion from kNN hits
        hit_ids = [r["id"] for r in vec_rows]
        graph_dist: dict[str, int] = {}
        if hit_ids:
            rows = self.store.execute(
                "MATCH p = (h:Memory)-[:ABOUT|SUPPORTS|CONTRADICTS|SUPERSEDES*1.." +
                str(max(1, hops)) + "]-(m:Memory) "
                "WHERE h.id IN $hits AND m.id <> h.id "
                "RETURN m.id AS id, min(length(p)) AS dist",
                {"hits": hit_ids},
            )
            for r in rows:
                d = int(r["dist"])
                if r["id"] not in graph_dist or d < graph_dist[r["id"]]:
                    graph_dist[r["id"]] = d
        # entity-name expansion: memories ABOUT entities that hits are ABOUT
        ent_rows = self.store.execute(
            "MATCH (h:Memory)-[:ABOUT]->(e:Entity)<-[:ABOUT]-(m:Memory) "
            "WHERE h.id IN $hits AND m.id <> h.id "
            "RETURN DISTINCT m.id AS id",
            {"hits": hit_ids},
        )
        for r in ent_rows:
            graph_dist.setdefault(r["id"], hops + 1)

        # signal 3: keyword overlap over tokens (all active/disputed memories)
        status_filter = "['active','disputed']" + (",'superseded'" if include_superseded else "")
        mem_rows = self.store.execute(
            f"MATCH (m:Memory) WHERE m.status IN {status_filter} "
            "RETURN m.id AS id, m.tokens AS tokens",
        )
        kw_score: dict[str, float] = {}
        for r in mem_rows:
            toks = set(r.get("tokens") or [])
            if not toks:
                continue
            overlap = len(qtokens & toks)
            if overlap:
                kw_score[r["id"]] = overlap / max(1, len(qtokens))

        # Reciprocal Rank Fusion
        all_ids = set(vec_rank) | set(graph_dist) | set(kw_score)
        vec_order = [r["id"] for r in sorted(vec_rows, key=lambda r: (-float(r["score"]), r["id"]))]
        vec_pos = {mid: i for i, mid in enumerate(vec_order)}
        kw_order = sorted(kw_score, key=lambda x: (-kw_score[x], -vec_score.get(x, 0.0), x))
        kw_pos = {mid: i for i, mid in enumerate(kw_order)}
        # graph signal: nearer first; among equals, more vector-similar first
        # (content-based ordering keeps fusion stable across random memory ids)
        graph_order = sorted(graph_dist, key=lambda x: (graph_dist[x], -vec_score.get(x, 0.0), x))
        graph_pos = {mid: i for i, mid in enumerate(graph_order)}

        scored = []
        for mid in all_ids:
            s_vec = 1.0 / (RRF_K + vec_pos[mid]) if mid in vec_pos else 0.0
            s_graph = 1.0 / (RRF_K + graph_pos[mid]) if mid in graph_pos else 0.0
            s_kw = 1.0 / (RRF_K + kw_pos[mid]) if mid in kw_pos else 0.0
            fused_score = s_vec + s_graph + s_kw
            scored.append((mid, fused_score, s_vec, s_graph, s_kw))
        # deterministic tie-break: fused score, then raw vector similarity, then id
        scored.sort(key=lambda t: (-t[1], -vec_score.get(t[0], 0.0), t[0]))

        # fetch details + provenance for top candidates
        top_ids = [t[0] for t in scored[: max(top_k * 3, top_k)]]
        details = self._memories_with_provenance(top_ids)
        by_id = {d["id"]: d for d in details}

        results = []
        for mid, fs, sv, sg, sk in scored:
            d = by_id.get(mid)
            if not d:
                continue
            if d["status"] == "superseded" and not include_superseded:
                continue
            if agent_id and d.get("agent_id") == agent_id:
                continue  # own memories are known; briefing handles sharing
            item = _memory_props(d)
            item.update({
                "fused_score": round(fs, 6),
                "scores": {"vector": round(sv, 6), "graph": round(sg, 6),
                           "keyword": round(sk, 6),
                           "vector_similarity": round(vec_score.get(mid, 0.0), 4)},
                "agent": {"id": d.get("agent_id"), "name": d.get("agent_name")},
                "session_id": d.get("session_id"),
                "source": {"kind": d.get("source_kind"), "ref": d.get("source_ref"),
                           "trust": d.get("source_trust")},
                "disputed": d.get("status") == "disputed",
                "contradicts": d.get("contradicts", []),
                "supports": d.get("supports", []),
                "superseded_by": d.get("superseded_by"),
                "entities": d.get("entities", []),
            })
            results.append(item)
            if len(results) >= top_k:
                break
        return {"query": query, "count": len(results), "results": results,
                "embedder": self.embedder.name()}

    def _memories_with_provenance(self, ids: list[str]) -> list[dict]:
        if not ids:
            return []
        rows = self.store.execute(
            "MATCH (m:Memory) WHERE m.id IN $ids "
            "OPTIONAL MATCH (a:Agent)-[:WROTE]->(m) "
            "OPTIONAL MATCH (s:Session)-[:PRODUCED]->(m) "
            "OPTIONAL MATCH (m)-[:SOURCED_FROM]->(src:Source) "
            "OPTIONAL MATCH (m)-[:ABOUT]->(e:Entity) "
            "OPTIONAL MATCH (m)-[cs:CONTRADICTS]->(cm:Memory) "
            "OPTIONAL MATCH (m)-[sp:SUPPORTS]->(sm:Memory) "
            "OPTIONAL MATCH (m)-[:SUPERSEDES]->(winner:Memory) "
            "OPTIONAL MATCH (loser:Memory)-[:SUPERSEDES]->(m) "
            "RETURN m.id AS id, m.text AS text, m.kind AS kind, m.subject AS subject, "
            "m.predicate AS predicate, m.value AS value, m.confidence AS confidence, "
            "m.status AS status, m.created_at AS created_at, m.valid_from AS valid_from, "
            "m.valid_to AS valid_to, m.source_trust AS source_trust, "
            "m.duplicate_of AS duplicate_of, "
            "a.id AS agent_id, a.name AS agent_name, s.id AS session_id, "
            "src.kind AS source_kind, src.ref AS source_ref, src.trust AS src_trust, "
            "collect(DISTINCT e.name) AS entities, "
            "collect(DISTINCT cm.id) AS contradicts, "
            "collect(DISTINCT sm.id) AS supports, "
            "collect(DISTINCT winner.id) AS supersedes_to, "
            "collect(DISTINCT loser.id) AS superseded_by_ids",
            {"ids": ids},
        )
        out = []
        for r in rows:
            d = dict(r)
            d["entities"] = [e for e in (d.get("entities") or []) if e]
            d["contradicts"] = [c for c in (d.get("contradicts") or []) if c]
            d["supports"] = [s for s in (d.get("supports") or []) if s]
            d["superseded_by"] = (d.get("superseded_by_ids") or [None])[0]
            out.append(d)
        return out

    # -- 3. trace_provenance ----------------------------------------------

    def trace_provenance(self, memory_id: str) -> dict:
        m = self.store.one(
            "MATCH (m:Memory {id: $id}) RETURN properties(m) AS props",
            {"id": memory_id})
        if not m:
            return {"error": f"memory {memory_id} not found"}
        mem = dict(m["props"])

        writers = self.store.execute(
            "MATCH (a:Agent)-[:WROTE]->(m:Memory {id: $id}) RETURN a.id AS id, a.name AS name, a.role AS role",
            {"id": memory_id})
        sessions = self.store.execute(
            "MATCH (s:Session)-[:PRODUCED]->(m:Memory {id: $id}) RETURN s.id AS id, s.label AS label, s.started_at AS started_at",
            {"id": memory_id})
        sources = self.store.execute(
            "MATCH (m:Memory {id: $id})-[:SOURCED_FROM]->(s:Source) "
            "RETURN s.id AS id, s.kind AS kind, s.ref AS ref, s.trust AS trust, s.created_at AS created_at",
            {"id": memory_id})
        toolcalls = self.store.execute(
            "MATCH (t:ToolCall)-[:EVIDENCES]->(m:Memory {id: $id}) "
            "OPTIONAL MATCH (a:Agent)-[:CALLED]->(t) "
            "RETURN t.id AS id, t.tool AS tool, t.summary AS summary, t.created_at AS created_at, "
            "a.id AS agent_id",
            {"id": memory_id})
        entities = self.store.execute(
            "MATCH (m:Memory {id: $id})-[:ABOUT]->(e:Entity) RETURN e.id AS id, e.name AS name, e.type AS type",
            {"id": memory_id})
        supports = self.store.execute(
            "MATCH (m:Memory {id: $id})-[:SUPPORTS]-(o:Memory) RETURN o.id AS id, o.text AS text, o.status AS status",
            {"id": memory_id})
        contradicts = self.store.execute(
            "MATCH (m:Memory {id: $id})-[:CONTRADICTS]-(o:Memory) RETURN o.id AS id, o.text AS text, o.status AS status",
            {"id": memory_id})

        # supersession chain: walk SUPERSEDES in both directions (BFS)
        chain = self._supersession_chain(memory_id)
        chain_ids = [c["id"] for c in chain]
        repairs = self.store.execute(
            "MATCH (r:Repair)-[:RESOLVES]->(m:Memory) WHERE m.id IN $ids "
            "OPTIONAL MATCH (a:Agent)-[:PERFORMED]->(r) "
            "RETURN r.id AS id, r.action AS action, r.rationale AS rationale, "
            "r.winner_id AS winner_id, r.loser_id AS loser_id, r.scores_json AS scores_json, "
            "r.actor_agent_id AS actor_agent_id, r.created_at AS created_at, "
            "collect(DISTINCT a.id) AS performed_by",
            {"ids": chain_ids or [memory_id]},
        )

        chain_text = [f"Memory {memory_id}: \"{mem.get('text','')}\""]
        for w in writers:
            chain_text.append(f"  written by agent {w['id']} ({w.get('name','')})")
        for s in sessions:
            chain_text.append(f"  produced in session {s['id']}")
        for s in sources:
            chain_text.append(f"  sourced from {s['kind']} ref={s.get('ref','')} trust={s.get('trust')}")
        for t in toolcalls:
            chain_text.append(f"  evidenced by tool call {t['id']} {t.get('tool','')} by {t.get('agent_id')}")
        for e in entities:
            chain_text.append(f"  about entity {e['name']} ({e.get('type')})")
        for c in contradicts:
            chain_text.append(f"  CONTRADICTS {c['id']}: \"{c.get('text','')}\" [{c.get('status')}]")
        for s in supports:
            chain_text.append(f"  SUPPORTS {s['id']}: \"{s.get('text','')}\" [{s.get('status')}]")
        for c in chain:
            if c["id"] != memory_id:
                chain_text.append(f"  supersession chain: {c['relation']} {c['id']} \"{c.get('text','')}\" [{c.get('status')}]")
        for r in repairs:
            chain_text.append(f"  repair {r['id']} ({r.get('action')}): {r.get('rationale','')}")

        return {
            "memory": mem,
            "writers": writers,
            "sessions": sessions,
            "sources": sources,
            "tool_calls": toolcalls,
            "entities": entities,
            "supports": supports,
            "contradicts": contradicts,
            "supersession_chain": chain,
            "repairs": repairs,
            "chain_text": chain_text,
        }

    def _supersession_chain(self, memory_id: str) -> list[dict]:
        """BFS over SUPERSEDES edges (undirected) collecting the full chain."""
        seen = {memory_id}
        frontier = [memory_id]
        rel_of: dict[str, str] = {}
        order = []
        while frontier:
            cur = frontier.pop(0)
            rows = self.store.execute(
                "MATCH (a:Memory)-[r:SUPERSEDES]->(b:Memory) "
                "WHERE a.id = $id OR b.id = $id "
                "RETURN a.id AS a, b.id AS b, r.detected_at AS ts",
                {"id": cur},
            )
            for r in rows:
                other = r["b"] if r["a"] == cur else r["a"]
                if other not in seen:
                    seen.add(other)
                    rel_of[other] = "superseded_by" if r["b"] == other else "supersedes"
                    frontier.append(other)
        ids = [i for i in seen if i != memory_id]
        if not ids:
            return []
        mems = self.store.execute(
            "MATCH (m:Memory) WHERE m.id IN $ids RETURN m.id AS id, m.text AS text, "
            "m.status AS status, m.created_at AS created_at",
            {"ids": ids},
        )
        out = []
        for m in mems:
            d = dict(m)
            d["relation"] = rel_of.get(d["id"], "linked")
            out.append(d)
        return out

    # -- 4. audit_conflicts -----------------------------------------------

    def audit_conflicts(self) -> dict:
        issues = []
        now = _now()

        # contradiction pairs: same subject+predicate, different values
        groups = self.store.execute(
            "MATCH (m:Memory) WHERE m.status IN ['active','disputed'] "
            "AND m.subject IS NOT NULL AND m.predicate IS NOT NULL "
            "RETURN m.subject AS subject, m.predicate AS predicate, "
            "collect({id: m.id, value: m.value_norm, status: m.status, "
            "trust: m.source_trust}) AS members",
        )
        pair_count = 0
        for g in groups:
            by_val: dict[str, list] = {}
            for mem in g["members"]:
                by_val.setdefault(mem.get("value") or "", []).append(mem)
            if len(by_val) < 2:
                continue
            ids = [m["id"] for m in g["members"]]
            # refresh CONTRADICTS edges between differing values
            flat = [m for v in by_val.values() for m in v]
            for i in range(len(flat)):
                for j in range(i + 1, len(flat)):
                    if flat[i].get("value") == flat[j].get("value"):
                        continue
                    pair_count += 1
                    self.store.execute(
                        "MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) "
                        "MERGE (a)-[r:CONTRADICTS]->(b) "
                        "ON CREATE SET r.detected_at = $ts, r.reason = 'audit_conflict'",
                        {"a": flat[i]["id"], "b": flat[j]["id"], "ts": now})
                    self.store.execute(
                        "MATCH (a:Memory {id: $a}), (b:Memory {id: $b}) "
                        "SET a.status = 'disputed', b.status = 'disputed'",
                        {"a": flat[i]["id"], "b": flat[j]["id"]})
            vals = {v: [m["id"] for m in ms] for v, ms in by_val.items()}
            issues.append({
                "type": "contradiction", "severity": "high",
                "subject": g["subject"], "predicate": g["predicate"],
                "values": vals, "evidence_ids": ids,
                "suggested_action": "propose_repair + apply_repair to supersede the weaker claim",
            })

        # stale: valid_to in the past but still active
        stale = self.store.execute(
            "MATCH (m:Memory) WHERE m.status = 'active' AND m.valid_to IS NOT NULL "
            "AND m.valid_to < $now RETURN m.id AS id, m.text AS text, m.valid_to AS valid_to",
            {"now": now})
        for r in stale:
            issues.append({"type": "stale", "severity": "medium", "id": r["id"],
                           "text": r.get("text"), "valid_to": r.get("valid_to"),
                           "evidence_ids": [r["id"]],
                           "suggested_action": "apply_repair to supersede or re-affirm"})

        # orphan: no SOURCED_FROM
        orphans = self.store.execute(
            "MATCH (m:Memory) WHERE NOT (m)-[:SOURCED_FROM]->(:Source) "
            "RETURN m.id AS id, m.text AS text")
        for r in orphans:
            issues.append({"type": "orphan", "severity": "low", "id": r["id"],
                           "text": r.get("text"), "evidence_ids": [r["id"]],
                           "suggested_action": "attach a Source or retract"})

        # low-trust-only: trust < 0.4 and no SUPPORTS
        low = self.store.execute(
            "MATCH (m:Memory) WHERE m.status IN ['active','disputed'] "
            "AND m.source_trust < 0.4 "
            "AND NOT (m)-[:SUPPORTS]-(:Memory) "
            "RETURN m.id AS id, m.text AS text, m.source_trust AS trust")
        for r in low:
            issues.append({"type": "low_trust", "severity": "medium", "id": r["id"],
                           "text": r.get("text"), "trust": r.get("trust"),
                           "evidence_ids": [r["id"]],
                           "suggested_action": "seek corroboration or supersede"})

        # near-duplicates: cosine > threshold, same subject
        dups = self._audit_near_duplicates()
        issues.extend(dups)

        sev_rank = {"high": 0, "medium": 1, "low": 2}
        issues.sort(key=lambda i: sev_rank.get(i.get("severity"), 9))
        return {"issues": issues, "count": len(issues), "pairs_checked": pair_count,
                "audited_at": now}

    def _audit_near_duplicates(self) -> list[dict]:
        rows = self.store.execute(
            "MATCH (m:Memory) WHERE m.status IN ['active','disputed'] "
            "AND m.subject IS NOT NULL RETURN m.id AS id, m.subject AS subject, "
            "m.embedding AS emb, m.text AS text")
        issues = []
        by_subj: dict[str, list] = {}
        for r in rows:
            by_subj.setdefault(r["subject"], []).append(r)
        for subj, members in by_subj.items():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    c = cosine(members[i]["emb"], members[j]["emb"])
                    if c > NEAR_DUP_COSINE:
                        issues.append({
                            "type": "near_duplicate", "severity": "low",
                            "subject": subj, "cosine": round(c, 4),
                            "evidence_ids": [members[i]["id"], members[j]["id"]],
                            "text_a": members[i].get("text"), "text_b": members[j].get("text"),
                            "suggested_action": "merge or retract the duplicate",
                        })
        return issues

    # -- 5/6. repair --------------------------------------------------------

    def _repair_score(self, mem_id: str) -> dict:
        m = self.store.one(
            "MATCH (m:Memory {id: $id}) RETURN m.source_trust AS trust, "
            "m.confidence AS conf, m.created_at AS created, m.id AS id",
            {"id": mem_id})
        supports = self.store.scalar(
            "MATCH (m:Memory {id: $id})-[:SUPPORTS]-(:Memory) RETURN count(*) AS c",
            {"id": mem_id}) or 0
        trust = float(m.get("trust") or 0.0)
        conf = float(m.get("conf") or 0.0)
        # recency: exponential decay, half-life ~180 days; deterministic
        try:
            created = datetime.fromisoformat(str(m["created"]))
            age_days = max(0.0, (datetime.now(timezone.utc) - created).total_seconds() / 86400)
        except Exception:
            age_days = 0.0
        recency = math.exp(-age_days / 180.0)
        support_norm = min(supports, 5) / 5.0
        score = 0.45 * trust + 0.25 * conf + 0.20 * recency + 0.10 * support_norm
        return {
            "id": mem_id, "score": round(score, 6),
            "components": {
                "source_trust": {"weight": 0.45, "value": trust,
                                 "contribution": round(0.45 * trust, 6)},
                "confidence": {"weight": 0.25, "value": conf,
                               "contribution": round(0.25 * conf, 6)},
                "recency": {"weight": 0.20, "value": round(recency, 6),
                            "age_days": round(age_days, 2),
                            "contribution": round(0.20 * recency, 6)},
                "support": {"weight": 0.10, "value": round(support_norm, 6),
                            "supports": supports,
                            "contribution": round(0.10 * support_norm, 6)},
            },
        }

    def propose_repair(self, memory_id_a: str, memory_id_b: str) -> dict:
        sa = self._repair_score(memory_id_a)
        sb = self._repair_score(memory_id_b)
        winner, loser = (sa, sb) if sa["score"] >= sb["score"] else (sb, sa)
        rationale = (
            f"{winner['id']} wins (score {winner['score']}) over {loser['id']} "
            f"(score {loser['score']}): higher source_trust/confidence/recency/support "
            f"blend. Repair supersedes the loser non-destructively."
        )
        return {"winner_id": winner["id"], "loser_id": loser["id"],
                "winner": winner, "loser": loser, "rationale": rationale,
                "action": "supersede"}

    def apply_repair(self, memory_id_a: str, memory_id_b: str,
                     actor_agent_id: str = "auditor",
                     rationale: str | None = None) -> dict:
        proposal = self.propose_repair(memory_id_a, memory_id_b)
        winner_id, loser_id = proposal["winner_id"], proposal["loser_id"]
        ts = _now()
        repair_id = _uid()
        scores_json = json.dumps({"winner": proposal["winner"],
                                  "loser": proposal["loser"]})
        rat = rationale or proposal["rationale"]

        self.ensure_agent(actor_agent_id, name=actor_agent_id, role="auditor")
        with self.store.transaction():
            self.store.execute(
                "MATCH (m:Memory {id: $id}) SET m.status = 'superseded', "
                "m.valid_to = $ts, m.disputed = false",
                {"id": loser_id, "ts": ts})
            self.store.execute(
                "MATCH (m:Memory {id: $id}) SET m.status = 'active', "
                "m.disputed = false",
                {"id": winner_id})
            self.store.execute(
                "MATCH (w:Memory {id: $w}), (l:Memory {id: $l}) "
                "CREATE (w)-[:SUPERSEDES {at: $ts, repair_id: $rid}]->(l)",
                {"w": winner_id, "l": loser_id, "ts": ts, "rid": repair_id})
            self.store.execute(
                "CREATE (r:Repair {id: $id, action: 'supersede', rationale: $rat, "
                "winner_id: $w, loser_id: $l, scores_json: $scores, "
                "actor_agent_id: $actor, created_at: $ts})",
                {"id": repair_id, "rat": rat, "w": winner_id, "l": loser_id,
                 "scores": scores_json, "actor": actor_agent_id, "ts": ts})
            self.store.execute(
                "MATCH (r:Repair {id: $rid}), (m:Memory) WHERE m.id IN [$w, $l] "
                "CREATE (r)-[:RESOLVES]->(m)",
                {"rid": repair_id, "w": winner_id, "l": loser_id})
            self.store.execute(
                "MATCH (a:Agent {id: $actor}), (r:Repair {id: $rid}) "
                "CREATE (a)-[:PERFORMED]->(r)",
                {"actor": actor_agent_id, "rid": repair_id})

        repair = self.store.one(
            "MATCH (r:Repair {id: $id}) RETURN properties(r) AS props",
            {"id": repair_id})
        repair = dict(repair["props"])
        return {"repair": repair, "proposal": proposal,
                "winner_id": winner_id, "loser_id": loser_id,
                "message": f"repair {repair_id}: {loser_id} superseded by {winner_id}"}

    # -- 7. agent_briefing -------------------------------------------------

    def agent_briefing(self, agent_id: str, topic: str | None = None,
                       top_k: int = 10) -> dict:
        self.ensure_agent(agent_id)
        query = topic or "shared memory briefing"
        recalled = self.recall(query, agent_id=agent_id, top_k=top_k,
                               include_disputed=True)
        results = recalled["results"]

        shared_in = [r for r in results if r.get("agent", {}).get("id") != agent_id]
        open_disputes = []
        for r in results:
            if r.get("disputed"):
                open_disputes.append({
                    "memory_id": r["id"], "text": r["text"],
                    "contradicts": r.get("contradicts", []),
                })
        repaired = self.store.execute(
            "MATCH (r:Repair) WHERE r.winner_id IN $ids OR r.loser_id IN $ids "
            "RETURN r.id AS id, r.action AS action, r.rationale AS rationale, "
            "r.winner_id AS winner_id, r.loser_id AS loser_id, r.created_at AS created_at",
            {"ids": [r["id"] for r in results] or ["__none__"]})

        lines = [f"Agent briefing for {agent_id} on topic: {query}", ""]
        lines.append("Shared-in facts (written by other agents):")
        for r in shared_in:
            lines.append(f"  - [{r['agent']['name']}] {r['text']} "
                         f"(status={r['status']}, trust={r['source']['trust']})")
        if open_disputes:
            lines.append("")
            lines.append("Open disputes:")
            for d in open_disputes:
                lines.append(f"  - DISPUTED: {d['text']} (vs {d['contradicts']})")
        if repaired:
            lines.append("")
            lines.append("Recent repairs touching these memories:")
            for r in repaired:
                lines.append(f"  - {r['action']}: {r['rationale']}")
        lines.append("")
        lines.append(f"Total relevant memories: {len(results)}")

        return {"agent_id": agent_id, "topic": topic,
                "results": results, "shared_in": shared_in,
                "open_disputes": open_disputes, "repairs": repaired,
                "briefing_text": "\n".join(lines)}

    # -- 8. log_tool_call ---------------------------------------------------

    def log_tool_call(self, agent_id: str, tool: str, summary: str,
                      session_id: str | None = None,
                      memory_text: str | None = None,
                      entities: list[str] | None = None,
                      subject: str | None = None, predicate: str | None = None,
                      value: str | None = None) -> dict:
        self.ensure_agent(agent_id)
        tc_id = _uid()
        ts = _now()
        self.store.execute(
            "CREATE (t:ToolCall {id: $id, agent_id: $agent, session_id: $sess, "
            "tool: $tool, summary: $summary, created_at: $ts})",
            {"id": tc_id, "agent": agent_id, "sess": session_id,
             "tool": tool, "summary": summary, "ts": ts})
        self.store.execute(
            "MATCH (a:Agent {id: $agent}), (t:ToolCall {id: $tid}) "
            "CREATE (a)-[:CALLED]->(t)",
            {"agent": agent_id, "tid": tc_id})
        out = {"tool_call_id": tc_id}
        if memory_text:
            out["memory"] = self.remember(
                agent_id=agent_id, text=memory_text, kind="observation",
                session_id=session_id, entities=entities,
                subject=subject, predicate=predicate, value=value,
                source_kind="tool_call", source_ref=f"tool_call:{tc_id}",
                source_trust=0.95, confidence=0.9, tool_call_id=tc_id)
        return out

    # -- 9. explore_entity --------------------------------------------------

    def explore_entity(self, name: str, depth: int = 2) -> dict:
        norm = _norm_text(name)
        ent = self.store.one(
            "MATCH (e:Entity) WHERE e.norm_name = $n OR toLower(e.name) = $n2 "
            "RETURN e.id AS id, e.name AS name, e.type AS type",
            {"n": norm, "n2": name.lower()})
        if not ent:
            # try fuzzy: entities mentioned in memory text
            return {"entity": None, "error": f"entity '{name}' not found"}
        eid = ent["id"]
        memories = self.store.execute(
            "MATCH (m:Memory)-[:ABOUT]->(e:Entity {id: $eid}) "
            "OPTIONAL MATCH (a:Agent)-[:WROTE]->(m) "
            "RETURN m.id AS id, m.text AS text, m.status AS status, "
            "m.subject AS subject, m.predicate AS predicate, m.value AS value, "
            "collect(DISTINCT a.name) AS writers",
            {"eid": eid})
        related = self.store.execute(
            "MATCH (e:Entity {id: $eid})-[r:RELATED_TO*1.." + str(max(1, depth)) +
            "]-(o:Entity) RETURN DISTINCT o.id AS id, o.name AS name, o.type AS type",
            {"eid": eid})
        disputes = self.store.execute(
            "MATCH (m:Memory)-[:ABOUT]->(e:Entity {id: $eid})-[:ABOUT]-(o:Memory) "
            "MATCH (m)-[:CONTRADICTS]-(o) RETURN m.id AS a, o.id AS b",
            {"eid": eid})
        return {"entity": ent, "memories": memories, "related_entities": related,
                "disputes": disputes}

    # -- 10. graph_stats ----------------------------------------------------

    def graph_stats(self) -> dict:
        labels = self.store.execute(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count")
        rels = self.store.execute(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count")
        mem_status = self.store.execute(
            "MATCH (m:Memory) RETURN m.status AS status, count(*) AS count")
        indexes = self.store.execute("SHOW INDEXES")
        size = 0
        try:
            size = os.path.getsize(self.store.path)
        except OSError:
            pass
        return {
            "store_path": self.store.path,
            "store_size_bytes": size,
            "nodes_by_label": {r["label"]: r["count"] for r in labels},
            "relationships_by_type": {r["type"]: r["count"] for r in rels},
            "memories_by_status": {r["status"]: r["count"] for r in mem_status},
            "indexes": indexes,
            "embedder": self.embedder.name(),
        }
