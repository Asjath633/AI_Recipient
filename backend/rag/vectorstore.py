"""
Vector store using FAISS + all-MiniLM-L6-v2 embeddings via LangChain.
Provides methods to build, save, load, and search the FAISS index.
"""

import os
import logging
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import VECTORSTORE_DIR, EMBEDDING_MODEL

logger = logging.getLogger("CampusVoice")

_embeddings = None
_vectorstore = None

FAISS_INDEX_NAME = "campus_index"


def get_embeddings():
    """Get or create the HuggingFace embeddings model (all-MiniLM-L6-v2)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vectorstore() -> FAISS | None:
    """Load the existing FAISS index from disk, or return None if it doesn't exist."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    index_path = os.path.join(VECTORSTORE_DIR, f"{FAISS_INDEX_NAME}.faiss")
    if os.path.exists(index_path):
        _vectorstore = FAISS.load_local(
            VECTORSTORE_DIR,
            get_embeddings(),
            index_name=FAISS_INDEX_NAME,
            allow_dangerous_deserialization=True,
        )
        return _vectorstore

    return None


def build_vectorstore(documents: list) -> FAISS:
    """
    Build a new FAISS vector store from LangChain Document objects
    and save it to disk.

    Args:
        documents: List of LangChain Document objects (with page_content and metadata).

    Returns:
        The built FAISS vector store.
    """
    global _vectorstore
    embeddings = get_embeddings()

    _vectorstore = FAISS.from_documents(documents, embeddings)
    _vectorstore.save_local(VECTORSTORE_DIR, index_name=FAISS_INDEX_NAME)

    logger.info(f"[VectorStore] FAISS index saved to {VECTORSTORE_DIR}")
    return _vectorstore


def reset_vectorstore():
    """Delete the FAISS index files from disk and clear cache."""
    global _vectorstore
    _vectorstore = None

    for ext in [".faiss", ".pkl"]:
        path = os.path.join(VECTORSTORE_DIR, f"{FAISS_INDEX_NAME}{ext}")
        if os.path.exists(path):
            os.remove(path)
            logger.info(f"[VectorStore] Deleted {path}")
