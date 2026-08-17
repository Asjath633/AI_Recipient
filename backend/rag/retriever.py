"""
Retriever module using LangChain FAISS.
Queries the FAISS vector store and returns relevant document chunks.
"""

from config import TOP_K_RESULTS
from rag.vectorstore import get_vectorstore


def retrieve_context(query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
    """
    Retrieve the top-k most relevant chunks from the FAISS index.

    Returns:
        A list of dicts with 'content' and 'metadata' keys.
    """
    vectorstore = get_vectorstore()
    if vectorstore is None:
        return []

    results = vectorstore.similarity_search_with_score(query, k=top_k)

    output = []
    for doc, score in results:
        output.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": float(score),
        })
    return output


def format_context(results: list[dict]) -> str:
    """
    Format retrieved chunks into a single context string
    suitable for injection into the LLM prompt.
    """
    if not results:
        return "No relevant information found in the knowledge base."

    context_parts = []
    for i, result in enumerate(results, 1):
        source = result.get("metadata", {}).get("source", "unknown")
        context_parts.append(
            f"--- Source [{i}]: {source} ---\n{result['content']}\n"
        )
    return "\n".join(context_parts)
