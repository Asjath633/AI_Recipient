"""
Document ingestion pipeline using LangChain.
Reads markdown files from data/, splits into chunks, embeds with
all-MiniLM-L6-v2, and stores in FAISS.
"""

import os
import glob
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from rag.vectorstore import build_vectorstore, reset_vectorstore

logger = logging.getLogger("CampusVoice")


def load_markdown_files(data_dir: str) -> list[Document]:
    """Recursively load all .md files as LangChain Document objects."""
    documents = []
    for filepath in glob.glob(os.path.join(data_dir, "**", "*.md"), recursive=True):
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append(Document(
            page_content=content,
            metadata={
                "source": os.path.relpath(filepath, data_dir),
                "filename": os.path.basename(filepath),
            },
        ))
    return documents


def ingest_documents() -> int:
    """
    Main ingestion entry point.
    1. Load markdown files from data/
    2. Split into chunks using LangChain RecursiveCharacterTextSplitter
    3. Embed with all-MiniLM-L6-v2 and store in FAISS

    Returns:
        Total number of chunks ingested.
    """
    # Reset existing index
    reset_vectorstore()

    # Load documents
    documents = load_markdown_files(DATA_DIR)
    logger.info(f"[Ingest] Loaded {len(documents)} documents from {DATA_DIR}")

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"[Ingest] Split into {len(chunks)} chunks")

    # Build FAISS index
    build_vectorstore(chunks)
    logger.info(f"[Ingest] FAISS index built with {len(chunks)} chunks")

    return len(chunks)
