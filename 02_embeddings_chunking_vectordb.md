# Step 2: Embeddings, Semantic Similarity, Chunking & Vector Databases

## 1. Document Processing
Raw files (`.txt`, `.md`, `.json`, `.csv`, `.pdf`) must be extracted into clean UTF-8 text while preserving metadata such as `filename`, `doc_id`, and structural boundaries.

## 2. Text Chunking
LLMs and embedding models have finite context windows, and embedding an entire 50-page document into a single vector dilutes specific topics. **Chunking** splits documents into focused units:
- **Chunk Size** (e.g., 500 characters): Small enough for precise retrieval, large enough to preserve meaning.
- **Chunk Overlap** (e.g., 80 characters): Prevents sentences or ideas split across boundaries from losing context.
- **Recursive / Boundary-Aware Splitting**: Prefers splitting on paragraphs (`\n\n`), then sentences (`. `), then words.

## 3. Embeddings & Semantic Similarity
An **embedding** maps text into a dense numerical vector $\mathbf{v} \in \mathbb{R}^d$ such that semantically similar texts lie close together in vector space.

**Cosine Similarity** measures the angle between two vectors $\mathbf{a}$ and $\mathbf{b}$:

$$\text{cosine\_similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|}$$

Values range from `-1` to `1` (or `0` to `1` for non-negative features), where `1.0` means identical direction.

## 4. Vector Databases
A **Vector Database** stores `(id, vector, text, metadata)` records and supports fast similarity search, filtering, and persistence.

In this project (`src/rag/vector_store.py`), we use a persistent **SQLite-backed Vector Store** (`data/vector_store.db`) that supports:
- Document & chunk upserts
- Cosine similarity top-k search with `min_score` filtering
- Document listing and deletion

## 5. Improving Retrieval Quality (Step 3)
Pure vector search can miss exact identifiers (error codes, acronyms, product names). To improve retrieval quality, this project implements:
1. **Hybrid Re-ranking**: Combines dense cosine similarity with lexical keyword overlap (normalized term frequency / exact match boost).
2. **Score Thresholding (`min_score`)**: Filters out low-relevance chunks so irrelevant noise never reaches the LLM.
3. **Chunk Overlap & Context Formatting**: Preserves surrounding context and numbers each chunk (`[1]`, `[2]`) for accurate citations.
