"""
Load and chunk FinQA examples into embeddable documents.

Each FinQA example has three parts that need separate treatment:
  - pre_text: paragraphs before the table
  - table: 2D list of financial data
  - post_text: paragraphs after the table

We create one document per chunk with metadata that allows the agent
to reconstruct the full context and trace back to the source.
"""

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


def table_to_markdown(table: list[list[str]]) -> str:
    """Convert a FinQA 2D table into a markdown string for embedding."""
    if not table:
        return ""
    header = "| " + " | ".join(str(c) for c in table[0]) + " |"
    separator = "| " + " | ".join("---" for _ in table[0]) + " |"
    rows = [
        "| " + " | ".join(str(c) for c in row) + " |"
        for row in table[1:]
    ]
    return "\n".join([header, separator] + rows)


def load_finqa(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return json.load(f)


def _source_prefix(filename: str) -> str:
    """
    Extract company ticker and year from filename and return a prefix string.
    e.g. 'ADI/2009/page_49.pdf' -> 'Source: ADI 2009'
    This is prepended to every chunk so embeddings capture the company/year,
    since 10-K documents never refer to themselves by ticker name.
    """
    parts = filename.split("/")
    if len(parts) >= 2:
        return f"Source: {parts[0]} {parts[1]}\n\n"
    return ""


def example_to_documents(example: dict[str, Any]) -> list[Document]:
    """
    Convert one FinQA example into a list of Documents.

    Strategy:
    - pre_text and post_text are joined into a single text chunk per example
      (they are short — mean ~12 sentences each — so no need to split further)
    - table is converted to markdown and stored as a separate chunk
    - Each chunk is prefixed with "Source: <TICKER> <YEAR>" so that
      retrieval queries mentioning a company name find the right document.
    Both chunks carry metadata linking them to the source example.
    """
    doc_id = example["id"]
    filename = example.get("filename", "")
    prefix = _source_prefix(filename)
    docs = []

    parts = filename.split("/")
    ticker = parts[0] if len(parts) >= 1 else ""
    year = parts[1] if len(parts) >= 2 else ""

    base_metadata = {
        "doc_id": doc_id,
        "filename": filename,
        "ticker": ticker,
        "year": year,
    }

    # --- Text chunk ---
    pre = " ".join(example.get("pre_text", []))
    post = " ".join(example.get("post_text", []))
    text_content = prefix + f"{pre}\n\n{post}".strip()
    if text_content:
        docs.append(Document(
            page_content=text_content,
            metadata={**base_metadata, "chunk_type": "text"},
        ))

    # --- Table chunk ---
    table = example.get("table", [])
    table_content = table_to_markdown(table)
    if table_content:
        docs.append(Document(
            page_content=prefix + table_content,
            metadata={**base_metadata, "chunk_type": "table"},
        ))

    return docs


def load_documents(path: str | Path) -> list[Document]:
    """Load all examples from a FinQA split and return flat list of Documents."""
    examples = load_finqa(path)
    docs = []
    for ex in examples:
        docs.extend(example_to_documents(ex))
    return docs
