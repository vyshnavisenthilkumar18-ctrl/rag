"""Embedding providers: LocalSemanticEmbedder (offline) and GeminiEmbedder."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol


TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight semantic synonym/stemming groups to improve offline recall
SYNONYM_MAP = {
    "rag": "retrieval augmented generation",
    "llms": "llm language model",
    "llm": "language model",
    "hallucination": "hallucinations fabricate ungrounded",
    "hallucinations": "hallucination fabricate ungrounded",
    "embeddings": "embedding vector vectors semantic",
    "embedding": "embeddings vector vectors semantic",
    "chunk": "chunking split segment",
    "chunking": "chunk split segment",
    "cosine": "similarity distance vector",
    "vectordb": "vector database store index",
    "wfh": "remote work home telecommute",
    "pto": "vacation leave time off",
}


def l2_normalize(vec: list[float]) -> list[float]:
    """Normalize a vector to unit L2 length."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    name: str
    dimension: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class LocalSemanticEmbedder:
    """
    Pure-Python deterministic dense embedder using signed feature hashing
    over unigrams, bigrams, character trigrams, and lightweight synonym expansion.
    Works 100% offline with zero external dependencies.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.name = f"local-semantic-{dimension}d"

    def _hash_feature(self, feature: str, weight: float, vec: list[float]) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        idx = raw % self.dimension
        sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        expanded: list[str] = []
        for tok in tokens:
            expanded.append(tok)
            if tok in SYNONYM_MAP:
                expanded.extend(SYNONYM_MAP[tok].split())

        for tok in expanded:
            self._hash_feature(f"w:{tok}", 1.5, vec)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._hash_feature(f"c3:{tok[i:i+3]}", 0.35, vec)

        for i in range(len(tokens) - 1):
            self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}", 1.1, vec)

        return l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class GeminiEmbedder:
    """Embedding provider backed by Google Gemini (google-genai)."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        from google import genai  # lazy import so offline mode never needs it

        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder")
        self.model = model or os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
        self.client = genai.Client(api_key=self.api_key)
        self.dimension = 768
        self.name = f"gemini:{self.model}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.models.embed_content(model=self.model, contents=texts)
        vectors = [list(e.values) for e in response.embeddings]
        if vectors:
            self.dimension = len(vectors[0])
        return [l2_normalize(v) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def get_embedder() -> Embedder:
    """Select GeminiEmbedder when GEMINI_API_KEY is set, else LocalSemanticEmbedder."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            return GeminiEmbedder(api_key=api_key)
        except Exception:
            pass
    return LocalSemanticEmbedder()
