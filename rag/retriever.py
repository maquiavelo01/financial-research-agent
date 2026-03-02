"""
Retriever module — queries the ChromaDB vector store for relevant document chunks.

Returns the top-K most similar chunks along with their similarity scores.
"""

from __future__ import annotations

import os
from typing import List, Tuple

from langchain_core.documents import Document

from config import TOP_K_RESULTS
from rag.vector_store import get_vector_store


def retrieve_documents(
    query: str, top_k: int = TOP_K_RESULTS
) -> List[Tuple[Document, float]]:
    """
    Retrieve the most relevant document chunks for a given query.

    Args:
        query: The natural-language question to search for.
        top_k: Number of results to return (default from config).

    Returns:
        A list of (Document, score) tuples sorted by relevance.
        Score is a *distance* — lower is more similar.
    """
    store = get_vector_store()
    results = store.similarity_search_with_relevance_scores(query, k=top_k)
    return results


def retrieve_context_string(query: str, top_k: int = TOP_K_RESULTS) -> str:
    """
    Convenience wrapper that returns retrieved chunks as a single formatted
    string suitable for injecting into a prompt.

    Each chunk is prefixed with its source filename and page number.
    """
    results = retrieve_documents(query, top_k)
    if not results:
        return "No relevant documents found in the knowledge base."

    parts: list[str] = []
    for i, (doc, score) in enumerate(results, 1):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "?")
        parts.append(
            f"--- Chunk {i} (source: {source}, page: {page}, score: {score:.3f}) ---\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)
