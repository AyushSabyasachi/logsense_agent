"""
retrieval/store.py
Wraps ChromaDB (local persistent) + Ollama embeddings (nomic-embed-text).
Provides semantic search, metadata filtering, and error aggregation.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import chromadb
import ollama

from config import CHROMA_PATH, COLLECTION, EMBED_MODEL, TOP_K
from ingestion.parser import LogChunk


# ── Helpers ────────────────────────────────────────────────────────────────────

def _embed(text: str) -> List[float]:
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return resp["embedding"]


def _chunk_to_meta(c: LogChunk) -> Dict[str, Any]:
    return {
        "source":    c.source,
        "level":     c.level,
        "timestamp": c.timestamp or "",
        "summary":   c.summary[:500],
    }


# ── LogStore ──────────────────────────────────────────────────────────────────

class LogStore:
    """Persistent vector store for log chunks."""

    def __init__(self) -> None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        self._col = client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Write ──────────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[LogChunk], progress_cb=None) -> int:
        """Embed and store chunks. Returns the number added."""
        added = 0
        for i, chunk in enumerate(chunks):
            # Skip if already stored (idempotent)
            if self._col.get(ids=[chunk.chunk_id])["ids"]:
                continue
            embedding = _embed(chunk.text)
            self._col.add(
                ids        = [chunk.chunk_id],
                embeddings = [embedding],
                documents  = [chunk.text],
                metadatas  = [_chunk_to_meta(chunk)],
            )
            added += 1
            if progress_cb:
                progress_cb(i + 1, len(chunks))
        return added

    def clear(self) -> None:
        self._col.delete(where={"source": {"$ne": "__none__"}})

    def count(self) -> int:
        return self._col.count()

    # ── Search ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        source: Optional[str] = None,
        top_k: int = TOP_K,
    ) -> List[Dict[str, Any]]:
        """Semantic search. Optionally filter by source."""
        q_emb = _embed(query)
        where = {"source": source} if source and source != "all" else None
        kwargs: Dict[str, Any] = {
            "query_embeddings": [q_emb],
            "n_results": min(top_k, max(self._col.count(), 1)),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        results = self._col.query(**kwargs)
        return self._unpack(results)

    # ── Filter by metadata ─────────────────────────────────────────────────────

    def filter_by_level(
        self,
        level: str,
        source: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Return chunks whose level matches (case-insensitive)."""
        where: Dict[str, Any] = {"level": level.upper()}
        if source and source != "all":
            where = {"$and": [{"level": level.upper()}, {"source": source}]}
        results = self._col.get(
            where   = where,
            limit   = limit,
            include = ["documents", "metadatas"],
        )
        return self._unpack_get(results)

    # ── Aggregation ────────────────────────────────────────────────────────────

    def count_by_level(self, source: Optional[str] = None) -> Dict[str, int]:
        """Return {level: count} for each severity."""
        counts: Dict[str, int] = {}
        where = {"source": source} if source and source != "all" else None
        for level in ("ERROR", "WARNING", "INFO", "DEBUG"):
            w: Dict[str, Any] = {"level": level}
            if where:
                w = {"$and": [{"level": level}, {"source": source}]}
            try:
                n = len(self._col.get(where=w, limit=9999)["ids"])
            except Exception:
                n = 0
            if n > 0:
                counts[level] = n
        return counts

    def get_recent(
        self,
        source: Optional[str] = None,
        n: int = 10,
    ) -> List[Dict[str, Any]]:
        """Return the most recently ingested n chunks (by store order)."""
        where = {"source": source} if source and source != "all" else None
        kwargs: Dict[str, Any] = {"limit": n, "include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        results = self._col.get(**kwargs)
        return self._unpack_get(results)

    def get_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        r = self._col.get(ids=[chunk_id], include=["documents", "metadatas"])
        items = self._unpack_get(r)
        return items[0] if items else None

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _unpack(results: Dict) -> List[Dict[str, Any]]:
        """Unpack chromadb.query() results into a flat list."""
        out = []
        docs  = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        ids   = results.get("ids", [[]])[0]
        for doc, meta, dist, rid in zip(docs, metas, dists, ids):
            out.append({
                "id":        rid,
                "text":      doc,
                "source":    meta.get("source", "?"),
                "level":     meta.get("level", "?"),
                "timestamp": meta.get("timestamp", ""),
                "summary":   meta.get("summary", doc[:120]),
                "score":     round(1 - dist, 4),
            })
        return out

    @staticmethod
    def _unpack_get(results: Dict) -> List[Dict[str, Any]]:
        """Unpack chromadb.get() results into a flat list."""
        out = []
        docs  = results.get("documents") or []
        metas = results.get("metadatas") or []
        ids   = results.get("ids") or []
        for doc, meta, rid in zip(docs, metas, ids):
            out.append({
                "id":        rid,
                "text":      doc,
                "source":    meta.get("source", "?"),
                "level":     meta.get("level", "?"),
                "timestamp": meta.get("timestamp", ""),
                "summary":   meta.get("summary", doc[:120]),
            })
        return out
