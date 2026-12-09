"""RelateStore: thin wrapper around relate.connect for AgentMesh Memory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import relate

from .embed import DIMS

DEFAULT_DB = "data/agentmesh.rl"
VEC_INDEX = "mem_vec"

SCHEMA_STATEMENTS = [
    # Unique id constraints on every entity label
    "CREATE CONSTRAINT agent_id_unique IF NOT EXISTS FOR (a:Agent) REQUIRE a.id IS UNIQUE",
    "CREATE CONSTRAINT session_id_unique IF NOT EXISTS FOR (s:Session) REQUIRE s.id IS UNIQUE",
    "CREATE CONSTRAINT memory_id_unique IF NOT EXISTS FOR (m:Memory) REQUIRE m.id IS UNIQUE",
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
    "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.norm_name IS UNIQUE",
    "CREATE CONSTRAINT source_id_unique IF NOT EXISTS FOR (s:Source) REQUIRE s.id IS UNIQUE",
    "CREATE CONSTRAINT toolcall_id_unique IF NOT EXISTS FOR (t:ToolCall) REQUIRE t.id IS UNIQUE",
    "CREATE CONSTRAINT repair_id_unique IF NOT EXISTS FOR (r:Repair) REQUIRE r.id IS UNIQUE",
    # Vector index for kNN recall over memory embeddings
    "CREATE VECTOR INDEX mem_vec IF NOT EXISTS FOR (m:Memory) ON (m.embedding) "
    "OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}}",
    # Fulltext index over memory text (available for SEARCH / future use)
    "CREATE FULLTEXT INDEX mem_text_ft IF NOT EXISTS FOR (m:Memory) ON EACH [m.text]",
]


def _to_plain(value: Any) -> Any:
    """Convert relate-native values (Vector, Temporal, Node) to JSON-safe forms."""
    if hasattr(value, "coordinate_type"):  # relate Vector
        vals = value.values
        if callable(vals):
            vals = vals()
        return [float(v) for v in vals]
    if hasattr(value, "kind") and hasattr(value, "text"):  # relate Temporal
        return value.text
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _row_to_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return {k: _to_plain(v) for k, v in row.items()}
    return {k: _to_plain(v) for k, v in dict(row).items()}


class RelateStore:
    """Owns the relate connection, schema bootstrap, and query helpers."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or os.environ.get("AGENTMESH_DB", DEFAULT_DB)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = relate.connect(self.path)
        self.init_schema()

    # -- schema ---------------------------------------------------------

    def init_schema(self) -> None:
        for stmt in SCHEMA_STATEMENTS:
            self.conn.execute(stmt)

    # -- query helpers ---------------------------------------------------

    def execute(self, query: str, params: dict | None = None) -> list[dict]:
        cur = self.conn.execute(query, params or {})
        return [_row_to_dict(r) for r in cur.fetchall()]

    def one(self, query: str, params: dict | None = None) -> dict | None:
        rows = self.execute(query, params)
        return rows[0] if rows else None

    def scalar(self, query: str, params: dict | None = None):
        row = self.one(query, params)
        return next(iter(row.values())) if row else None

    # -- transactions ----------------------------------------------------

    def transaction(self):
        """Context manager: autocommit off, commit on success, rollback on error."""
        return _Txn(self.conn)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self) -> "RelateStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _Txn:
    def __init__(self, conn) -> None:
        self.conn = conn

    def __enter__(self):
        self.conn.autocommit = False
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        finally:
            self.conn.autocommit = True
        return False
