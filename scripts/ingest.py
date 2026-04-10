"""
One-time ingestion script: loads train split, embeds, and persists to Chroma.
Embeds in small batches with retry backoff to respect OpenAI TPM limits.

Usage:
    PYTHONPATH=. poetry run python scripts/ingest.py
"""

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


def build_vectorstore_batched(documents: list[Document], batch_size: int = BATCH_SIZE) -> Chroma:
    embeddings = get_embeddings()

    # Initialize empty Chroma collection
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )

    total = len(documents)
    for i in range(0, total, batch_size):
        batch = documents[i: i + batch_size]
        attempt = 0
        while True:
            try:
                vectorstore.add_documents(batch)
                print(f"  Ingested {min(i + batch_size, total)}/{total} chunks")
                break
            except RateLimitError as e:
                attempt += 1
                wait = 60 * attempt  # back off 60s, 120s, 180s...
                print(f"  Rate limit hit, waiting {wait}s before retry {attempt}...")
                time.sleep(wait)

    return vectorstore


def main():
    if CHROMA_PATH.exists():
        print(f"Chroma DB already exists at {CHROMA_PATH}. Delete it to re-ingest.")
        return

    print(f"Loading documents from {DATA_PATH}...")
    docs = load_documents(DATA_PATH)
    print(f"Loaded {len(docs)} chunks ({sum(1 for d in docs if d.metadata['chunk_type'] == 'text')} text, "
          f"{sum(1 for d in docs if d.metadata['chunk_type'] == 'table')} table)")

    print(f"Embedding in batches of {BATCH_SIZE}...")
    build_vectorstore_batched(docs)
    print(f"\nDone. Vectorstore saved to {CHROMA_PATH}")


if __name__ == "__main__":
    main()
