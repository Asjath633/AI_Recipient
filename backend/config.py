"""
Configuration module for CampusVoice-AI.
Loads environment variables and defines application settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

# --- Model Settings ---
WHISPER_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "llama-3.3-70b-versatile"   
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_v3")

# --- RAG Settings ---
VECTORSTORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectorstore")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 5

# --- Server Settings ---
HOST = "0.0.0.0"
PORT = 8000
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# --- Prompt Settings ---
PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")
RECEPTIONIST_PROMPT_PATH = os.path.join(PROMPT_DIR, "receptionist_prompt.md")
