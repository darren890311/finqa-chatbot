"""
Tools available to the FinQA agent:
  1. retrieve  — semantic search over Chroma (text + table chunks)
  2. calculate — safe arithmetic evaluator for multi-step financial math
"""

import ast
import math
import operator
import re

from langchain_core.tools import tool

from src.ingestion.vectorstore import load_vectorstore

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()
    return _vectorstore


MAX_CHUNK_CHARS = 600  # truncate long chunks to keep context small


@tool
def retrieve(query: str, k: int = 4, ticker: str = "", year: str = "") -> str:
    """
    Search the FinQA knowledge base for financial context relevant to the query.
    Returns up to k text and table chunks. Always call this before answering
    any question that requires financial figures.

    Args:
        query: Natural language search query
        k: Number of chunks to retrieve (default 4)
        ticker: Optional company ticker to restrict search (e.g. "V", "ETR", "DVN")
        year: Optional year to restrict search (e.g. "2008", "2011")
    """
    vs = _get_vectorstore()

    where: dict | None = None
    if ticker and year:
        where = {"$and": [{"ticker": {"$eq": ticker}}, {"year": {"$eq": year}}]}
    elif ticker:
        where = {"ticker": {"$eq": ticker}}
    elif year:
        where = {"year": {"$eq": year}}

    docs = vs.similarity_search(query, k=k, filter=where) if where else vs.similarity_search(query, k=k)
    if not docs and where:
        # Metadata filter returned nothing (e.g. doc not yet ingested) — fall back
        docs = vs.similarity_search(query, k=k)

    if not docs:
        return "No relevant context found."

    parts = []
    for i, doc in enumerate(docs, 1):
        chunk_type = doc.metadata.get("chunk_type", "unknown")
        doc_id = doc.metadata.get("doc_id", "unknown")
        content = doc.page_content
        if len(content) > MAX_CHUNK_CHARS:
            content = content[:MAX_CHUNK_CHARS] + "... [truncated]"
        parts.append(f"[{i}] ({chunk_type} | {doc_id})\n{content}")

    return "\n\n---\n\n".join(parts)


# Safe operators for calculate tool
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    """Recursively evaluate a safe arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    elif isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    else:
        raise ValueError(f"Unsafe or unsupported expression: {ast.dump(node)}")


@tool
def calculate(expression: str) -> str:
    """
    Safely evaluate an arithmetic expression and return the result.
    Use this for any multi-step financial calculation (percentages, ratios,
    differences, growth rates, etc.). Do NOT attempt mental arithmetic.

    Supports: +, -, *, /, ** and parentheses.
    Examples:
      calculate("(3.8 / 100) * 1000")  -> 38.0
      calculate("(23158 - 6427) / 6427 * 100")  -> 260.38...

    Args:
        expression: A Python-style arithmetic expression using only numbers and operators.
    """
    # Strip any accidental % signs or $ signs the LLM might include
    cleaned = re.sub(r"[%$,]", "", expression).strip()
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _safe_eval(tree)
        # Round to 4 decimal places for readability
        rounded = round(result, 4)
        return str(rounded)
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:
        return f"Error evaluating expression: {e}"
