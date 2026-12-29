# Retrieval-Augmented Generation (RAG) Architecture Guide

## Why RAG?
Large Language Models (LLMs) suffer from hallucinations when asked about private, recent, or domain-specific facts not present in their pre-training weights. Retrieval-Augmented Generation (RAG) solves this by grounding the LLM's response in retrieved external documents.

## End-to-End Pipeline
1. **Document Processing**: Load raw files (.txt, .md, .json, .csv, .pdf) and normalize whitespace.
2. **Text Chunking**: Split documents into overlapping chunks (for example, 500 characters with 80-character overlap) so each chunk fits cleanly in an embedding model and preserves boundary context.
3. **Embeddings**: Convert each chunk into a dense vector representation capturing semantic meaning.
4. **Vector Database**: Store chunk vectors and metadata in a persistent vector index for fast cosine similarity search.
5. **Retrieval & Re-ranking**: Embed the user query, retrieve top-k candidates, and optionally apply hybrid re-ranking (combining vector similarity with lexical keyword overlap) to improve precision.
6. **LLM Generation**: Inject the top-k retrieved chunks into a grounded system prompt instructing the model to cite sources and refuse when context is missing.
