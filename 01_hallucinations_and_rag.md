# Step 1: Understanding LLM Hallucinations & Retrieval-Augmented Generation (RAG)

## 1. What Are LLM Hallucinations?

Large Language Models (LLMs) generate text by predicting the next token based on patterns learned during pre-training. Because they optimize for fluency and plausibility rather than verified truth, they can produce **hallucinations** — confident, grammatically correct statements that are factually wrong, fabricated, or ungrounded.

### Common Causes of Hallucinations
1. **Knowledge Cutoff**: Pre-trained weights are frozen at a point in time and lack recent events or updates.
2. **Missing Private / Domain Data**: An LLM has never seen your internal company policies, codebase, or personal notes.
3. **Parametric Memory Compression**: Facts stored implicitly in billions of weights can blur together, causing fabricated citations, APIs, or dates.
4. **Prompt Pressure**: When asked a specific question without context, models tend to guess rather than admit uncertainty.

---

## 2. How RAG Solves Hallucinations

**Retrieval-Augmented Generation (RAG)** separates **reasoning/language fluency** (the LLM) from **factual knowledge** (an external, updatable knowledge base).

Instead of relying solely on parametric memory, a RAG pipeline:
1. **Retrieves** the most relevant passages from your documents at query time.
2. **Augments** the prompt with those exact passages as grounded context.
3. **Generates** an answer constrained to that context, with explicit source citations (`[1]`, `[2]`).
4. **Refuses Gracefully** when the retrieved context does not contain the answer (controlled via similarity thresholds and strict system instructions).

### Benefits of RAG over Fine-Tuning Alone
- **Up-to-date**: Add, edit, or delete documents in seconds without retraining.
- **Verifiable**: Every claim maps back to a retrieved document chunk and similarity score.
- **Cost-effective**: No GPU training runs required for new knowledge.
- **Access Control**: Only retrieve documents the user is permitted to see.
