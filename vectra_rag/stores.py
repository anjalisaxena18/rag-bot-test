"""Vector store backends: SQLite (zero-setup local), Postgres+pgvector, and Pinecone."""

from __future__ import annotations

import json
import math
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from vectra_rag.config import Settings
from vectra_rag.kb_loader import KBChunk

@dataclass(frozen=True)
class SearchMatch:
    chunk_id: str
    doc_id: str
    title: str
    status: str
    effective_date: str
    section: str
    text: str
    score: float


class VectorStore(ABC):
    """Abstract interface for KB chunk storage and metadata-filtered retrieval."""

    @abstractmethod
    def clear(self) -> None:
        """Delete existing KB records before a fresh ingestion."""

    @abstractmethod
    def upsert(self, chunks: Sequence[KBChunk], embeddings: Sequence[Sequence[float]]) -> int:
        """Store chunks with metadata and embeddings; returns count upserted."""

    @abstractmethod
    def query(
        self,
        embedding: Sequence[float],
        top_k: int = 4,
        status_filter: str = "current",
    ) -> list[SearchMatch]:
        """Return top-k matches filtered by `status == status_filter`."""


def _cosine_similarity(query_vec: Sequence[float], row_vec: Sequence[float]) -> float:
    dot = 0.0
    q_sq = 0.0
    r_sq = 0.0
    for q, r in zip(query_vec, row_vec):
        dot += q * r
        q_sq += q * q
        r_sq += r * r
    if q_sq == 0.0 or r_sq == 0.0:
        return 0.0
    return dot / (math.sqrt(q_sq) * math.sqrt(r_sq))


class SQLiteVectorStore(VectorStore):
    """Local file-backed vector store with SQL metadata columns and cosine similarity."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if not Path(self.db_path).exists():
            self._init_schema()

    def _connect(self, read_only: bool = False) -> sqlite3.Connection:
        path_obj = Path(self.db_path)
        if read_only and path_obj.exists():
            conn = sqlite3.connect(f"{path_obj.resolve().as_uri()}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    section TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kb_chunks_status ON kb_chunks(status)"
            )

    def clear(self) -> None:
        self._init_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks")

    def upsert(self, chunks: Sequence[KBChunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        self._init_schema()
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.title,
                c.status,
                c.effective_date,
                c.owner,
                c.section,
                c.source_file,
                c.text,
                json.dumps(list(emb)),
            )
            for c, emb in zip(chunks, embeddings)
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO kb_chunks (
                    chunk_id, doc_id, title, status, effective_date,
                    owner, section, source_file, text, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    title = excluded.title,
                    status = excluded.status,
                    effective_date = excluded.effective_date,
                    owner = excluded.owner,
                    section = excluded.section,
                    source_file = excluded.source_file,
                    text = excluded.text,
                    embedding_json = excluded.embedding_json
                """,
                rows,
            )
        return len(rows)

    def query(
        self,
        embedding: Sequence[float],
        top_k: int = 4,
        status_filter: str = "current",
    ) -> list[SearchMatch]:
        if not Path(self.db_path).exists():
            return []
        with self._connect(read_only=True) as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, doc_id, title, status, effective_date, section, text, embedding_json
                FROM kb_chunks
                WHERE status = ?
                """,
                (status_filter,),
            ).fetchall()

        if not rows:
            return []

        scored = [
            (
                _cosine_similarity(embedding, json.loads(row["embedding_json"])),
                row,
            )
            for row in rows
        ]
        scored.sort(key=lambda item: item[0], reverse=True)

        return [
            SearchMatch(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                title=row["title"],
                status=row["status"],
                effective_date=row["effective_date"],
                section=row["section"],
                text=row["text"],
                score=float(score),
            )
            for score, row in scored[:top_k]
        ]


class PgVectorStore(VectorStore):
    """PostgreSQL + pgvector backend storing metadata columns alongside embeddings."""

    def __init__(self, dsn: str, dimensions: int = 1536) -> None:
        self.dsn = dsn
        self.dimensions = dimensions
        self._init_schema()

    def _connect(self):
        import psycopg

        return psycopg.connect(self.dsn)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS kb_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        status TEXT NOT NULL,
                        effective_date TEXT NOT NULL,
                        owner TEXT NOT NULL,
                        section TEXT NOT NULL,
                        source_file TEXT NOT NULL,
                        text TEXT NOT NULL,
                        embedding vector({self.dimensions}) NOT NULL
                    )
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_pg_kb_chunks_status ON kb_chunks(status)"
                )
            conn.commit()

    def clear(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE kb_chunks")
            conn.commit()

    def upsert(self, chunks: Sequence[KBChunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        with self._connect() as conn:
            with conn.cursor() as cur:
                for chunk, emb in zip(chunks, embeddings):
                    vec_literal = "[" + ",".join(f"{x:.8f}" for x in emb) + "]"
                    cur.execute(
                        """
                        INSERT INTO kb_chunks (
                            chunk_id, doc_id, title, status, effective_date,
                            owner, section, source_file, text, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            doc_id = EXCLUDED.doc_id,
                            title = EXCLUDED.title,
                            status = EXCLUDED.status,
                            effective_date = EXCLUDED.effective_date,
                            owner = EXCLUDED.owner,
                            section = EXCLUDED.section,
                            source_file = EXCLUDED.source_file,
                            text = EXCLUDED.text,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.title,
                            chunk.status,
                            chunk.effective_date,
                            chunk.owner,
                            chunk.section,
                            chunk.source_file,
                            chunk.text,
                            vec_literal,
                        ),
                    )
            conn.commit()
        return len(chunks)

    def query(
        self,
        embedding: Sequence[float],
        top_k: int = 4,
        status_filter: str = "current",
    ) -> list[SearchMatch]:
        vec_literal = "[" + ",".join(f"{x:.8f}" for x in embedding) + "]"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, doc_id, title, status, effective_date, section, text,
                           1 - (embedding <=> %s::vector) AS score
                    FROM kb_chunks
                    WHERE status = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_literal, status_filter, vec_literal, top_k),
                )
                rows = cur.fetchall()

        return [
            SearchMatch(
                chunk_id=row[0],
                doc_id=row[1],
                title=row[2],
                status=row[3],
                effective_date=row[4],
                section=row[5],
                text=row[6],
                score=float(row[7]),
            )
            for row in rows
        ]


class PineconeVectorStore(VectorStore):
    """Pinecone cloud vector store backend with metadata filtering."""

    def __init__(self, api_key: str, index_name: str, namespace: str = "kb") -> None:
        if not api_key:
            raise ValueError("PINECONE_API_KEY is required for the Pinecone backend")
        from pinecone import Pinecone

        self.pc = Pinecone(api_key=api_key)
        self.index = self.pc.Index(index_name)
        self.namespace = namespace

    def clear(self) -> None:
        self.index.delete(delete_all=True, namespace=self.namespace)

    def upsert(self, chunks: Sequence[KBChunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        vectors = [
            {
                "id": chunk.chunk_id,
                "values": list(emb),
                "metadata": {**chunk.metadata(), "text": chunk.text},
            }
            for chunk, emb in zip(chunks, embeddings)
        ]
        self.index.upsert(vectors=vectors, namespace=self.namespace)
        return len(vectors)

    def query(
        self,
        embedding: Sequence[float],
        top_k: int = 4,
        status_filter: str = "current",
    ) -> list[SearchMatch]:
        res = self.index.query(
            vector=list(embedding),
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace,
            filter={"status": {"$eq": status_filter}},
        )
        matches = []
        for item in res.get("matches", []):
            meta = item.get("metadata", {})
            matches.append(
                SearchMatch(
                    chunk_id=item["id"],
                    doc_id=meta.get("doc_id", ""),
                    title=meta.get("title", ""),
                    status=meta.get("status", ""),
                    effective_date=meta.get("effective_date", ""),
                    section=meta.get("section", ""),
                    text=meta.get("text", ""),
                    score=float(item.get("score", 0.0)),
                )
            )
        return matches


def build_vector_store(settings: Settings) -> VectorStore:
    """Factory returning the configured vector store backend."""
    backend = settings.vector_backend
    if backend == "sqlite":
        return SQLiteVectorStore(settings.sqlite_db_path)
    if backend == "pgvector":
        return PgVectorStore(settings.pgvector_dsn, dimensions=settings.embedding_dimensions)
    if backend == "pinecone":
        return PineconeVectorStore(
            api_key=settings.pinecone_api_key,
            index_name=settings.pinecone_index_name,
            namespace=settings.pinecone_namespace,
        )
    raise ValueError(
        f"Unsupported VECTOR_BACKEND='{backend}'. Choose 'sqlite', 'pgvector', or 'pinecone'."
    )
