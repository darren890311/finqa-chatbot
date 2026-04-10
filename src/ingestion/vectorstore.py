"""
Build and persist the Chroma vector store from FinQA documents.
"""

from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

CHROMA_PATH = Path("chroma_db")
COLLECTION_NAME = "finqa"


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-small")


def build_vectorstore(documents: list[Document], persist_path: Path = CHROMA_PATH) -> Chroma:
    """Embed documents and persist to Chroma."""
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(persist_path),
    )
    return vectorstore


def load_vectorstore(persist_path: Path = CHROMA_PATH) -> Chroma:
    """Load an existing Chroma vectorstore from disk."""
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_path),
    )
