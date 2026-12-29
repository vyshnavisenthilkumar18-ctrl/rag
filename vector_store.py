"""Persistent SQLite-backed Vector Database for storing and searching chunk embeddings."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from src.rag.chunker import TextChunk
from src.rag.embeddings import cosine_similarity


@dataclass
class SearchResult:
    """A retrieved chunk with its similarity score and metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    text: str
    score: float
    metadata: dict[str, Any]


class VectorStore:
    """SQLite-backed vector database with cosine similarity search."""

    def __init__(self, db_path: str | Path = "data/vector_store.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    embedder TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        char_count: int,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        embedder_name: str,
        doc_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or replace a document and all of its chunk embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, char_count, chunk_count, embedder, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    char_count,
                    len(chunks),
                    embedder_name,
                    json.dumps(doc_metadata or {}),
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, filename, chunk_index, text, embedding_json, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.filename,
                        chunk.chunk_index,
                        chunk.text,
                        json.dumps(vec),
                        json.dumps(chunk.metadata),
                    )
                    for chunk, vec in zip(chunks, embeddings)
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its chunks by doc_id."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def list_documents(self) -> list[dict[str, Any]]:
        """Return metadata for all indexed documents."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, filename, char_count, chunk_count, embedder, created_at
                FROM documents
                ORDER BY created_at DESC, filename ASC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        min_score: float = 0.0,
        doc_id: str | None = None,
    ) -> list[SearchResult]:
        """Find the top_k most similar chunks using cosine similarity."""
        with self._connect() as conn:
            if doc_id:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunks").fetchall()

        results: list[SearchResult] = []
        for row in rows:
            vec = json.loads(row["embedding_json"])
            score = cosine_similarity(query_embedding, vec)
            if score >= min_score:
                results.append(
                    SearchResult(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        filename=row["filename"],
                        chunk_index=row["chunk_index"],
                        text=row["text"],
                        score=round(score, 4),
                        metadata=json.loads(row["metadata_json"]),
                    )
                )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def stats(self) -> dict[str, Any]:
        """Return overall vector store counts."""
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {
            "documents": doc_count,
            "chunks": chunk_count,
            "db_path": str(self.db_path),
        }
