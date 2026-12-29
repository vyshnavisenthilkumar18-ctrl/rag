"""End-to-end tests for the Module 04 RAG pipeline and FastAPI endpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.app import app
from src.rag.chunker import TextChunker
from src.rag.document_loader import load_file, load_text
from src.rag.embeddings import LocalSemanticEmbedder, cosine_similarity
from src.rag.llm import LocalGroundedLLM
from src.rag.pipeline import RAGPipeline


class TestRAGPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_vectors.db"
        self.pipeline = RAGPipeline(
            db_path=self.db_path,
            chunk_size=220,
            chunk_overlap=40,
            embedder=LocalSemanticEmbedder(),
            llm=LocalGroundedLLM(),
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_document_loading_and_chunking(self) -> None:
        sample_path = (
            Path(__file__).resolve().parent.parent
            / "sample_docs"
            / "company_remote_work_policy.md"
        )
        doc = load_file(sample_path)
        self.assertGreater(len(doc.content), 100)

        chunker = TextChunker(chunk_size=200, chunk_overlap=40)
        chunks = chunker.chunk_document(doc)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].doc_id, doc.doc_id)
        self.assertEqual(chunks[0].filename, "company_remote_work_policy.md")

    def test_json_and_csv_loading(self) -> None:
        json_doc = load_text("config.json", '{"rag": true, "top_k": 4}')
        self.assertIn('"rag": true', json_doc.content)

        csv_doc = load_text("metrics.csv", "model,score\nrag,0.95\n")
        self.assertIn("model, score", csv_doc.content)

    def test_semantic_similarity_ordering(self) -> None:
        embedder = LocalSemanticEmbedder()
        v_query = embedder.embed_query("How does RAG prevent hallucinations?")
        v_relevant = embedder.embed_query(
            "Retrieval-Augmented Generation grounds LLMs to reduce hallucinations."
        )
        v_unrelated = embedder.embed_query("Banana bread recipe with walnuts and butter.")

        self.assertGreater(
            cosine_similarity(v_query, v_relevant),
            cosine_similarity(v_query, v_unrelated),
        )

    def test_end_to_end_ingest_query_and_delete(self) -> None:
        sample_dir = Path(__file__).resolve().parent.parent / "sample_docs"
        for p in sorted(sample_dir.iterdir()):
            self.pipeline.ingest_file(p)

        docs = self.pipeline.vector_store.list_documents()
        self.assertEqual(len(docs), 3)

        resp = self.pipeline.query("What is the home office stipend?", top_k=3)
        self.assertIn("$1,000", resp.answer)
        self.assertGreater(len(resp.citations), 0)
        self.assertEqual(resp.citations[0]["filename"], "company_remote_work_policy.md")

        # Unrelated query with high min_score should refuse gracefully
        refusal = self.pipeline.query("Who won the 1998 chess championship?", min_score=0.85)
        self.assertIn("could not find relevant information", refusal.answer.lower())

        # Delete one document
        target_id = docs[0]["doc_id"]
        self.assertTrue(self.pipeline.vector_store.delete_document(target_id))
        self.assertEqual(len(self.pipeline.vector_store.list_documents()), 2)

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        ingest = client.post(
            "/api/documents/text",
            json={
                "filename": "test_note.txt",
                "content": "Project Apollo uses FastAPI and SQLite vector search for Q&A.",
            },
        )
        self.assertEqual(ingest.status_code, 200)
        doc_id = ingest.json()["report"]["doc_id"]

        chat = client.post(
            "/api/chat",
            json={"question": "What database does Project Apollo use?", "top_k": 2},
        )
        self.assertEqual(chat.status_code, 200)
        body = chat.json()
        self.assertIn("SQLite", body["answer"])
        self.assertGreaterEqual(len(body["citations"]), 1)

        delete = client.delete(f"/api/documents/{doc_id}")
        self.assertEqual(delete.status_code, 200)


if __name__ == "__main__":
    unittest.main()
