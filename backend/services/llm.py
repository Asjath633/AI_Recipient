"""
LLM service using Groq Llama 3.3 70B Versatile.
Handles prompt construction and response generation.
"""

from groq import Groq
from config import GROQ_API_KEY, LLM_MODEL, RECEPTIONIST_PROMPT_PATH

client = Groq(api_key=GROQ_API_KEY)

_system_prompt = None


def _load_system_prompt() -> str:
    """Load the receptionist system prompt from file."""
    global _system_prompt
    if _system_prompt is None:
        with open(RECEPTIONIST_PROMPT_PATH, "r", encoding="utf-8") as f:
            _system_prompt = f.read()
    return _system_prompt


async def generate_response(query: str, context: str) -> str:
    """
    Generate a response using Groq Llama 3.3 70B Versatile,
    grounded in the provided RAG context.

    Args:
        query: The user's question.
        context: Retrieved context from the FAISS knowledge base.

    Returns:
        The LLM-generated response string.
    """
    system_prompt = _load_system_prompt()

    messages = [
        {
            "role": "system",
            "content": f"{system_prompt}\n\n---\n## Retrieved Context:\n{context}"
        },
        {
            "role": "user",
            "content": query
        }
    ]

    chat_completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=1024,
    )

    return chat_completion.choices[0].message.content.strip()
