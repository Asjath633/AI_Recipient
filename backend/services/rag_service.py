"""
RAG Service — Orchestrates retrieval and generation.
Ties together FAISS retriever and Groq Llama 3.3 to produce grounded answers.
"""

from rag.retriever import retrieve_context, format_context
from services.llm import generate_response


async def get_rag_response(query: str) -> str:
    """
    End-to-end RAG pipeline:
    1. Retrieve relevant context from FAISS (all-MiniLM-L6-v2 embeddings)
    2. Format the context
    3. Generate a grounded response via Groq Llama 3.3 70B

    Args:
        query: The user's question.

    Returns:
        The AI-generated response grounded in campus knowledge.
    """
    # Step 1: Retrieve from FAISS
    results = retrieve_context(query)

    # Step 2: Format context for LLM
    context = format_context(results)

    # Step 3: Generate via Groq Llama 3.3
    response = await generate_response(query, context)

    return response
