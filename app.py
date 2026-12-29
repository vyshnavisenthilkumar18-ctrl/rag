"""FastAPI web server for 'Chat With Your Documents' RAG application."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.rag.pipeline import RAGPipeline

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
DB_PATH = os.getenv("VECTOR_DB_PATH", str(BASE_DIR / "data" / "vector_store.db"))

app = FastAPI(
    title="Chat With Your Documents — RAG System",
    description="Module 04: RAG, Embeddings & Vector Databases",
    version="1.0.0",
)

pipeline = RAGPipeline(db_path=DB_PATH)


class TextDocumentRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=12)
    min_score: float = Field(default=0.08, ge=0.0, le=1.0)
    use_hybrid: bool = Field(default=True)
    doc_id: str | None = Field(default=None)


@app.get("/")
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedder": pipeline.embedder.name,
        "llm": pipeline.llm.name,
        "stats": pipeline.vector_store.stats(),
    }


@app.get("/api/documents")
def list_documents() -> dict:
    return {
        "documents": pipeline.vector_store.list_documents(),
        "stats": pipeline.vector_store.stats(),
    }


@app.post("/api/documents/text")
def ingest_text_document(payload: TextDocumentRequest) -> dict:
    try:
        report = pipeline.ingest_text(filename=payload.filename, text=payload.content)
        return {"status": "indexed", "report": asdict(report)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/documents/load-samples")
def load_sample_documents() -> dict:
    if not SAMPLE_DOCS_DIR.exists():
        raise HTTPException(status_code=404, detail="sample_docs directory not found")

    reports = []
    for path in sorted(SAMPLE_DOCS_DIR.iterdir()):
        if path.is_file():
            try:
                reports.append(asdict(pipeline.ingest_file(path)))
            except ValueError:
                continue
    return {"status": "loaded", "count": len(reports), "reports": reports}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    deleted = pipeline.vector_store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/chat")
def chat_with_documents(payload: ChatRequest) -> dict:
    response = pipeline.query(
        question=payload.question,
        top_k=payload.top_k,
        min_score=payload.min_score,
        use_hybrid=payload.use_hybrid,
        doc_id=payload.doc_id,
    )
    return asdict(response)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)
