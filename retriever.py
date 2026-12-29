"""Retriever with dense vector search and hybrid lexical re-ranking."""

from __future__ import annotations

import re

from src.rag.embeddings import Embedder
from src.rag.vector_store import SearchResult, VectorStore

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
}


def _keywords(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1}


def _lexical_overlap_score(query: str, passage: str) -> float:
    q_terms = _keywords(query)
    if not q_terms:
        return 0.0
    p_terms = _keywords(passage)
    if not p_terms:
        return 0.0
    overlap = len(q_terms & p_terms)
    return overlap / len(q_terms)


class HybridRetriever:
    """
    Retrieves candidate chunks from the VectorStore and optionally re-ranks them
    using a weighted blend of semantic cosine similarity and lexical keyword overlap.
    """

    def __init__(self, embedder: Embedder, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.08,
        use_hybrid: bool = True,
        doc_id: str | None = None,
    ) -> list[SearchResult]:
        query_vec = self.embedder.embed_query(query)
        candidate_k = max(top_k * 3, 10) if use_hybrid else top_k

        candidates = self.vector_store.search(
            query_embedding=query_vec,
            top_k=candidate_k,
            min_score=0.0 if use_hybrid else min_score,
            doc_id=doc_id,
        )

        if not use_hybrid:
            return candidates

        reranked: list[SearchResult] = []
        for item in candidates:
            lex_score = _lexical_overlap_score(query, item.text)
            hybrid_score = round((0.7 * item.score) + (0.3 * lex_score), 4)
            if hybrid_score >= min_score:
                reranked.append(
                    SearchResult(
                        chunk_id=item.chunk_id,
                        doc_id=item.doc_id,
                        filename=item.filename,
                        chunk_index=item.chunk_index,
                        text=item.text,
                        score=hybrid_score,
                        metadata={
                            **item.metadata,
                            "vector_score": item.score,
                            "lexical_score": round(lex_score, 4),
                        },
                    )
                )

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]
