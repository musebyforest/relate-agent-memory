"""Deterministic, keyless text embeddings for AgentMesh Memory.

Default: a local hashing embedder producing 384-dim L2-normalized vectors.
It is fully deterministic (hashlib.md5, never Python's salted hash()), so the
same text yields the same vector on every run and every machine.

Optional: if AGENTMESH_EMBED_API_KEY is set, an OpenAI-compatible embeddings
endpoint is used instead (AGENTMESH_EMBED_BASE_URL / _MODEL / _DIMS).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request

DIMS = 384

_TOKEN_RE = re.compile(r"[a-z0-9]+|[一-鿿]|[ぁ-んァ-ヶ]")
_CJK_RE = re.compile(r"[一-鿿ぁ-んァ-ヶ]")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens plus CJK chars and bigrams."""
    text = text.lower()
    tokens = _TOKEN_RE.findall(text)
    # CJK bigrams capture word order that single chars lose
    cjk = _CJK_RE.findall(text)
    for i in range(len(cjk) - 1):
        tokens.append(cjk[i] + cjk[i + 1])
    return tokens


def _signed_hash(token: str) -> tuple[int, int]:
    """Return (bucket, sign) for a token via md5. Deterministic across runs."""
    h = hashlib.md5(token.encode("utf-8")).digest()
    bucket = int.from_bytes(h[:4], "little") % DIMS
    sign = 1 if h[4] & 1 else -1
    return bucket, sign


def local_embed(text: str, dims: int = DIMS) -> list[float]:
    """TF-weighted signed hashing (feature hashing) embedder, L2-normalized."""
    vec = [0.0] * dims
    counts: dict[str, int] = {}
    for tok in tokenize(text):
        counts[tok] = counts.get(tok, 0) + 1
    for tok, tf in counts.items():
        h = hashlib.md5(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(h[:4], "little") % dims
        sign = 1.0 if h[4] & 1 else -1.0
        vec[bucket] += sign * (1.0 + math.log(tf))
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


class RemoteEmbedder:
    """OpenAI-compatible embeddings endpoint. Used only when a key is set."""

    def __init__(self) -> None:
        self.base_url = os.environ.get(
            "AGENTMESH_EMBED_BASE_URL", "https://api.openai.com"
        ).rstrip("/")
        self.model = os.environ.get("AGENTMESH_EMBED_MODEL", "text-embedding-3-small")
        self.api_key = os.environ["AGENTMESH_EMBED_API_KEY"]
        self.dims = int(os.environ.get("AGENTMESH_EMBED_DIMS", str(DIMS)))

    def embed(self, text: str) -> list[float]:
        body = json.dumps({"model": self.model, "input": text}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        vec = data["data"][0]["embedding"]
        if len(vec) != self.dims:
            vec = (vec + [0.0] * self.dims)[: self.dims]
        return vec


class Embedder:
    """Picks remote embedder when AGENTMESH_EMBED_API_KEY is set, else local."""

    def __init__(self, force_local: bool = False) -> None:
        self.remote = None
        if not force_local and os.environ.get("AGENTMESH_EMBED_API_KEY"):
            try:
                self.remote = RemoteEmbedder()
            except Exception:
                self.remote = None

    @property
    def dims(self) -> int:
        return self.remote.dims if self.remote else DIMS

    def embed(self, text: str) -> list[float]:
        if self.remote:
            return self.remote.embed(text)
        return local_embed(text)

    def name(self) -> str:
        return f"remote:{self.remote.model}" if self.remote else "local-hashing-384"
