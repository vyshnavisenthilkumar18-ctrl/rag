"""Interactive CLI for 'Chat With Your Documents'."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.rag.pipeline import RAGPipeline

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat With Your Documents (RAG CLI)")
    parser.add_argument("--db", default="data/vector_store.db", help="Path to SQLite vector DB")
    parser.add_argument("--ingest", nargs="*", default=[], help="File paths to ingest")
    parser.add_argument("--load-samples", action="store_true", help="Load built-in sample_docs/")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    pipeline = RAGPipeline(db_path=args.db)

    if args.load_samples:
        sample_dir = Path(__file__).resolve().parent.parent / "sample_docs"
        for path in sorted(sample_dir.iterdir()):
            if path.is_file():
                report = pipeline.ingest_file(path)
                print(f"[Indexed] {report.filename} -> {report.chunk_count} chunks ({report.duration_ms} ms)")

    for file_path in args.ingest:
        report = pipeline.ingest_file(file_path)
        print(f"[Indexed] {report.filename} -> {report.chunk_count} chunks ({report.duration_ms} ms)")

    print(f"\nReady! Embedder: {pipeline.embedder.name} | LLM: {pipeline.llm.name}")
    print("Type your question (or 'exit' to quit):\n")

    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        response = pipeline.query(question=question, top_k=args.top_k)
        print(f"\nAssistant>\n{response.answer}\n")
        if response.citations:
            print("Sources:")
            for c in response.citations:
                print(f"  [{c['index']}] {c['filename']} (chunk {c['chunk_index']}, score={c['score']})")
        print()


if __name__ == "__main__":
    main()
