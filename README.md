# Chat With Your Documents — RAG, Embeddings & Vector Databases (Module 04)

A complete, end-to-end **Retrieval-Augmented Generation (RAG)** application that lets you upload documents, chunk and embed them into a persistent local vector database, retrieve relevant context with optional hybrid re-ranking, and chat with your documents with source citations.

```
Document ──▶ Chunking ──▶ Embeddings ──▶ Vector DB ──▶ Retrieval ──▶ LLM ──▶ Grounded Answer
```

## Key Features

- **Anti-Hallucination Grounded Q&A**: Strict context-only prompting with inline source citations (`[1]`, `[2]`) and similarity scores.
- **Document Processing**: Supports `.txt`, `.md`, `.json`, and `.csv` files, raw text input, and built-in sample documents.
- **Recursive Text Chunking**: Sentence/paragraph-aware chunking with configurable `chunk_size` and `chunk_overlap` plus character-offset metadata.
- **Pluggable Embeddings**:
  - **Gemini Embedder** (`google-genai`) when `GEMINI_API_KEY` is configured.
  - **Local Semantic Embedder** (pure-Python deterministic dense vector embedder) for 100% offline, zero-cost execution.
- **Persistent Vector Database**: SQLite-backed vector store (`data/vector_store.db`) with cosine similarity search, metadata storage, and document management.
- **Retrieval Quality Optimization**:
  - Configurable `top_k` and `min_score` similarity threshold.
  - **Hybrid Re-ranking** combining dense cosine similarity with lexical keyword overlap (BM25-style term matching).
- **Web UI + REST API + CLI**:
  - FastAPI backend + responsive dark-mode chat interface with live pipeline trace.
  - Interactive terminal CLI (`python -m src.cli`).

## Project Structure

```
module-04-rag-chat-with-documents/
├── docs/
│   ├── 01_hallucinations_and_rag.md
│   └── 02_embeddings_chunking_vectordb.md
├── sample_docs/
│   ├── rag_architecture_guide.md
│   ├── company_remote_work_policy.md
│   └── vector_databases_notes.txt
├── src/
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── document_loader.py
│   │   ├── chunker.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   ├── llm.py
│   │   └── pipeline.py
│   ├── static/
│   │   └── index.html
│   ├── app.py
│   └── cli.py
├── tests/
│   └── test_rag_pipeline.py
├── .env.example
├── .gitignore
├── LINKEDIN_POST.md
├── README.md
└── requirements.txt
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Configure Gemini API Key
Copy `.env.example` to `.env` and add your Gemini API key. If omitted, the app automatically runs in **Local Offline Mode** using the built-in semantic embedder and grounded extractive synthesizer.

```bash
cp .env.example .env
```

### 3. Run the Web App
```bash
python -m uvicorn src.app:app --reload --port 8000
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

### 4. Or Run the CLI
```bash
python -m src.cli --load-samples
```

### 5. Run Tests
```bash
python -m unittest discover -s tests -v
```
