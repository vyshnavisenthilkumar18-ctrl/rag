"""End-to-end RAG Pipeline: Document -> Chunking -> Embeddings -> Vector DB -> Retrieval -> LLM -> Answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.rag.chunker import TextChunker
from src.rag.document_loader import LoadedDocument, load_file, load_text
from src.rag.embeddings import Embedder, get_embedder
from src.rag.llm import LLMProvider, get_llm
from src.rag.retriever import HybridRetriever
from src.rag.vector_store import SearchResult, VectorStore


@dataclass
class IngestReport:
    """Summary of a document ingestion run."""

    doc_id: str
    filename: str
    char_count: int
    chunk_count: int
    embedder: str
    duration_ms: float


@dataclass
class RAGResponse:
    """Complete output of a RAG query including citations and pipeline trace."""

    question: str
    answer: str
    citations: list[dict[str, Any]]
    pipeline_trace: dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """Orchestrates document ingestion and grounded Q&A."""

    def __init__(
        self,
        db_path: str | Path = "data/vector_store.db",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        embedder: Embedder | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = embedder or get_embedder()
        self.vector_store = VectorStore(db_path=db_path)
        self.retriever = HybridRetriever(self.embedder, self.vector_store)
        self.llm = llm or get_llm()

    def _ingest_loaded(self, doc: LoadedDocument) -> IngestReport:
        t0 = time.perf_counter()
        chunks = self.chunker.chunk_document(doc)
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.vector_store.upsert_document(
            doc_id=doc.doc_id,
            filename=doc.filename,
            char_count=len(doc.content),
            chunks=chunks,
            embeddings=embeddings,
            embedder_name=self.embedder.name,
            doc_metadata=doc.metadata,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return IngestReport(
            doc_id=doc.doc_id,
            filename=doc.filename,
            char_count=len(doc.content),
            chunk_count=len(chunks),
            embedder=self.embedder.name,
            duration_ms=elapsed_ms,
        )

    def ingest_file(self, file_path: str | Path) -> IngestReport:
        """Load, chunk, embed, and store a file from disk."""
        doc = load_file(file_path)
        return self._ingest_loaded(doc)

    def ingest_text(self, filename: str, text: str) -> IngestReport:
        """Load, chunk, embed, and store raw text."""
        doc = load_text(filename=filename, raw_text=text, source="upload")
        return self._ingest_loaded(doc)

    def query(
        self,
        question: str,
        top_k: int = 4,
        min_score: float = 0.08,
        use_hybrid: bool = True,
        doc_id: str | None = None,
    ) -> RAGResponse:
        """Execute Retrieval -> Prompt Augmentation -> LLM Generation."""
        t0 = time.perf_counter()
        results: list[SearchResult] = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            min_score=min_score,
            use_hybrid=use_hybrid,
            doc_id=doc_id,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        answer = self.llm.generate(question=question, contexts=results)
        generation_ms = round((time.perf_counter() - t1) * 1000, 2)

        citations = [
            {
                "index": idx,
                "chunk_id": res.chunk_id,
                "doc_id": res.doc_id,
                "filename": res.filename,
                "chunk_index": res.chunk_index,
                "score": res.score,
                "excerpt": res.text,
            }
            for idx, res in enumerate(results, start=1)
        ]

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            pipeline_trace={
                "steps": [
                    "Document",
                    "Chunking",
                    "Embeddings",
                    "Vector DB",
                    "Retrieval" + (" (Hybrid)" if use_hybrid else " (Dense)"),
                    "LLM",
                    "Answer",
                ],
                "embedder": self.embedder.name,
                "llm": self.llm.name,
                "retrieved_chunks": len(results),
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
            },
        )
