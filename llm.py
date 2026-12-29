"""Grounded LLM generation with Gemini and offline extractive fallback."""

from __future__ import annotations

import os
import re
from typing import Protocol

from src.rag.vector_store import SearchResult

SYSTEM_INSTRUCTION = (
    "You are a helpful, accurate document assistant. "
    "Answer the user's question using ONLY the provided context chunks. "
    "Cite your sources inline using bracketed numbers like [1], [2]. "
    "If the provided context does not contain enough information to answer, "
    "explicitly state that the answer is not found in the uploaded documents—do NOT guess or fabricate."
)


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks with numbered citation tags."""
    blocks = []
    for idx, res in enumerate(results, start=1):
        blocks.append(
            f"[{idx}] Source: {res.filename} (chunk {res.chunk_index}, score {res.score:.2f})\n"
            f"{res.text}"
        )
    return "\n\n".join(blocks)


class LLMProvider(Protocol):
    """Protocol for answer generation providers."""

    name: str

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        ...


class GeminiLLM:
    """Grounded answer generator powered by Google Gemini (google-genai)."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        from google import genai
        from google.genai import types

        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiLLM")
        self.model = model or os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
        self.client = genai.Client(api_key=self.api_key)
        self._types = types
        self.name = f"gemini:{self.model}"

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return (
                "I could not find relevant information in your uploaded documents to answer "
                "this question. Try uploading a related document or lowering the minimum score."
            )

        context_block = format_context(contexts)
        prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer (grounded strictly in the context above, with [n] citations):"
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()


class LocalGroundedLLM:
    """
    Deterministic offline grounded synthesizer.
    Extracts and combines the most relevant sentences from retrieved chunks with [n] citations.
    """

    def __init__(self) -> None:
        self.name = "local-grounded-synthesizer"

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return (
                "I could not find relevant information in your uploaded documents to answer "
                "this question. Try uploading a related document or lowering the minimum score."
            )

        q_words = {
            w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2
        }

        scored_sentences: list[tuple[float, int, str]] = []
        for idx, res in enumerate(contexts, start=1):
            sentences = re.split(r"(?<=[.!?])\s+|\n+", res.text.strip())
            for sent in sentences:
                clean = sent.strip().lstrip("#-* ").strip()
                if len(clean) < 15:
                    continue
                s_words = set(re.findall(r"[a-z0-9]+", clean.lower()))
                overlap = len(q_words & s_words)
                score = overlap + res.score
                scored_sentences.append((score, idx, clean))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        picked: list[str] = []
        seen: set[str] = set()
        for _, idx, sent in scored_sentences:
            if sent in seen:
                continue
            seen.add(sent)
            picked.append(f"{sent} [{idx}]")
            if len(picked) >= 4:
                break

        if not picked:
            top = contexts[0]
            return f"Based on your documents: {top.text[:300].strip()} [1]"

        return "Based on your documents:\n\n" + " ".join(picked)


def get_llm() -> LLMProvider:
    """Select GeminiLLM when GEMINI_API_KEY is set, else LocalGroundedLLM."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            return GeminiLLM(api_key=api_key)
        except Exception:
            pass
    return LocalGroundedLLM()
