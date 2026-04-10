"""
Ingestion script: embeds FinQA documents and persists to Chroma.

Usage:
    # First-time build from train split:
    PYTHONPATH=. poetry run python scripts/ingest.py

    # Append additional splits without re-embedding existing docs:
    PYTHONPATH=. poetry run python scripts/ingest.py --add data/dev.json
    PYTHONPATH=. poetry run python scripts/ingest.py --add data/test.json
"""

import argparse
from dotenv import load_dotenv

load_dotenv()

import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from openai import RateLimitError

from src.ingestion.loader import load_documents
from src.ingestion.vectorstore import get_embeddings, CHROMA_PATH, COLLECTION_NAME

DATA_PATH = Path("data/train.json")
BATCH_SIZE = 500  # chunks per batch — safe for 1M TPM limit


def _add_documents_batched(vectorstore: Chroma, documents: list[Document], batch_size: int = BATCH_SIZE) -> None:
    total = len(documents)
    for i in range(0, total, batch_size):
        batch = documents[i: i + batch_size]
        attempt = 0
        while True:
            try:
                vectorstore.add_documents(batch)
                print(f"  Ingested {min(i + batch_size, total)}/{total} chunks")
                break
            except RateLimitError:
                attempt += 1
                wait = 60 * attempt
                print(f"  Rate limit hit, waiting {wait}s before retry {attempt}...")
                time.sleep(wait)


def build_vectorstore_batched(documents: list[Document], batch_size: int = BATCH_SIZE) -> Chroma:
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )
    _add_documents_batched(vectorstore, documents, batch_size)
    return vectorstore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--add",
        metavar="DATA_PATH",
        help="Append this JSON split to the existing vectorstore instead of building from scratch",
    )
    args = parser.parse_args()

    if args.add:
        add_path = Path(args.add)
        if not CHROMA_PATH.exists():
            print(f"No vectorstore found at {CHROMA_PATH}. Run without --add first.")
            return
        print(f"Appending {add_path} to existing vectorstore...")
        docs = load_documents(add_path)
        n_text = sum(1 for d in docs if d.metadata["chunk_type"] == "text")
        n_table = sum(1 for d in docs if d.metadata["chunk_type"] == "table")
        print(f"Loaded {len(docs)} chunks ({n_text} text, {n_table} table)")

        embeddings = get_embeddings()
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_PATH),
        )
        _add_documents_batched(vectorstore, docs)
        print(f"\nDone. Appended {len(docs)} chunks to {CHROMA_PATH}")
        return

    # Fresh build from train split
    if CHROMA_PATH.exists():
        print(f"Chroma DB already exists at {CHROMA_PATH}. Delete it to re-ingest.")
        return

    print(f"Loading documents from {DATA_PATH}...")
    docs = load_documents(DATA_PATH)
    n_text = sum(1 for d in docs if d.metadata["chunk_type"] == "text")
    n_table = sum(1 for d in docs if d.metadata["chunk_type"] == "table")
    print(f"Loaded {len(docs)} chunks ({n_text} text, {n_table} table)")

    print(f"Embedding in batches of {BATCH_SIZE}...")
    build_vectorstore_batched(docs)
    print(f"\nDone. Vectorstore saved to {CHROMA_PATH}")


if __name__ == "__main__":
    main()
