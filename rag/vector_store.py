"""
ChromaDB vector store setup.

Provides a persistent ChromaDB collection backed by Gemini embeddings.
The collection is stored on disk so documents only need to be embedded once.
"""

import chromadb
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL,
    GOOGLE_API_KEY,
)


def get_embedding_function() -> GoogleGenerativeAIEmbeddings:
    """Return a Gemini embedding function for use with LangChain / Chroma."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def get_vector_store() -> Chroma:
    """Return a persistent Chroma vector store wired to Gemini embeddings."""
    embedding_fn = get_embedding_function()
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embedding_fn,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    return vector_store


def get_chroma_client() -> chromadb.ClientAPI:
    """Return the raw chromadb client (useful for inspecting the collection)."""
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
