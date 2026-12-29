"""Boundary-aware recursive text chunker with overlap and source metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.rag.document_loader import LoadedDocument


@dataclass
class TextChunk:
    """A single chunk of a LoadedDocument."""

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """Split documents into overlapping chunks while respecting natural boundaries."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _find_split_end(self, text: str, start: int, max_end: int) -> int:
        """Prefer splitting on paragraph, newline, sentence, or space boundaries."""
        if max_end >= len(text):
            return len(text)

        window = text[start:max_end]
        min_keep = max(1, int(self.chunk_size * 0.4))

        for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
            idx = window.rfind(sep)
            if idx >= min_keep:
                return start + idx + len(sep)
        return max_end

    def chunk_document(self, doc: LoadedDocument) -> list[TextChunk]:
        """Split a LoadedDocument into ordered TextChunk objects."""
        text = doc.content
        chunks: list[TextChunk] = []
        start = 0
        index = 0
        text_len = len(text)

        while start < text_len:
            max_end = min(start + self.chunk_size, text_len)
            end = self._find_split_end(text, start, max_end)
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc.doc_id}_chunk_{index}",
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        chunk_index=index,
                        text=chunk_text,
                        start_char=start,
                        end_char=end,
                        metadata={
                            **doc.metadata,
                            "filename": doc.filename,
                            "chunk_index": index,
                        },
                    )
                )
                index += 1

            if end >= text_len:
                break

            next_start = max(end - self.chunk_overlap, start + 1)
            start = next_start

        return chunks
