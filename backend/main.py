"""
CampusVoice-AI — Main FastAPI Application
AI-powered campus receptionist with Voice I/O and RAG.
Stack: Groq Whisper + Groq Llama 3.3 + LangChain/FAISS + ElevenLabs TTS
"""

import logging
import traceback

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import os
import uvicorn

from config import HOST, PORT, DEBUG
from services.speech_to_text import transcribe_audio
from services.rag_service import get_rag_response
from services.text_to_speech import synthesize_speech
from rag.ingest import ingest_documents

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("CampusVoice")

app = FastAPI(
    title="CampusVoice-AI",
    description="AI-powered campus receptionist with Voice I/O and RAG",
    version="1.0.0",
)

# --- Mount frontend ---
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.on_event("startup")
async def startup_event():
    """Auto-ingest documents if FAISS index doesn't exist yet."""
    from config import VECTORSTORE_DIR
    index_path = os.path.join(VECTORSTORE_DIR, "campus_index.faiss")
    if not os.path.exists(index_path):
        logger.info("[STARTUP] No FAISS index found -- running auto-ingestion...")
        try:
            count = ingest_documents()
            logger.info(f"[STARTUP] Auto-ingested {count} chunks into FAISS successfully.")
        except Exception as e:
            logger.error(f"[STARTUP] Auto-ingestion failed: {e}")
    else:
        logger.info("[STARTUP] FAISS index found — skipping ingestion.")


@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.post("/api/voice")
async def voice_query(audio: UploadFile = File(...)):
    """
    Full voice pipeline:
    1. Groq Whisper → transcribe audio to text
    2. LangChain/FAISS RAG → retrieve context
    3. Groq Llama 3.3 → generate response
    4. ElevenLabs → synthesize response to speech
    """
    try:
        # 1. Speech → Text (Groq Whisper)
        logger.info("[VOICE] Step 1: Transcribing audio...")
        transcript = await transcribe_audio(audio)
        if not transcript:
            raise HTTPException(status_code=400, detail="Could not transcribe audio.")
        logger.info(f"[VOICE] Transcript: {transcript}")

        # 2 & 3. RAG retrieval + LLM generation (FAISS + Groq Llama)
        logger.info("[VOICE] Step 2-3: RAG retrieval + LLM generation...")
        response_text = await get_rag_response(transcript)
        logger.info(f"[VOICE] Response: {response_text[:100]}...")

        # 4. Text → Speech (ElevenLabs)
        logger.info("[VOICE] Step 4: Synthesizing speech...")
        audio_bytes = await synthesize_speech(response_text)
        logger.info("[VOICE] Pipeline complete!")

        return JSONResponse(content={
            "transcript": transcript,
            "response": response_text,
            "audio_base64": audio_bytes,  # base64-encoded audio
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[VOICE] Error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat_query(payload: dict):
    """Text-only chat: RAG retrieval + Groq Llama 3.3 response."""
    query = payload.get("query", "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    response_text = await get_rag_response(query)

    return JSONResponse(content={
        "query": query,
        "response": response_text,
    })


@app.post("/api/chat-with-voice")
async def chat_with_voice(payload: dict):
    """Text chat with TTS audio response."""
    query = payload.get("query", "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    response_text = await get_rag_response(query)
    audio_bytes = await synthesize_speech(response_text)

    return JSONResponse(content={
        "query": query,
        "response": response_text,
        "audio_base64": audio_bytes,
    })


@app.post("/api/tts")
async def text_to_speech(payload: dict):
    """Standalone TTS endpoint — convert text to ElevenLabs speech."""
    text = payload.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    audio_bytes = await synthesize_speech(text)
    return JSONResponse(content={"audio_base64": audio_bytes})


@app.post("/api/ingest")
async def run_ingestion():
    """Re-ingest all documents in data/ into FAISS vector store."""
    try:
        count = ingest_documents()
        return JSONResponse(content={"message": f"Ingested {count} chunks into FAISS successfully."})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "stack": {
        "stt": "Groq Whisper Large V3 Turbo",
        "llm": "Groq Llama 3.3 70B Versatile",
        "rag": "LangChain + FAISS",
        "embeddings": "all-MiniLM-L6-v2",
        "tts": "ElevenLabs",
    }}


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=DEBUG)
