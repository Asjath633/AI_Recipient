# 🎓 CampusVoice-AI

> An AI-powered campus receptionist with voice interaction and RAG-based knowledge retrieval.

## Features
- 🎤 **Voice Input** — Speak your question using Groq Whisper
- 💬 **Text Chat** — Type questions in the chat interface
- 🧠 **RAG Pipeline** — Answers grounded in department knowledge via ChromaDB
- 🤖 **Gemini LLM** — Intelligent responses from Google Gemini

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Edit `.env` with your API keys:
```
GROQ_API_KEY=your_key
GEMINI_API_KEY=your_key
```

### 3. Ingest Knowledge Base
```bash
curl -X POST http://localhost:8000/api/ingest
```

### 4. Run the Server
```bash
cd backend
python main.py
```

Open `http://localhost:8000` in your browser.

## Project Structure
```
CampusVoice-AI/
├── backend/          # FastAPI server, RAG, services
├── data/             # Knowledge base (markdown files)
├── vectorstore/      # ChromaDB persistent storage
├── frontend/         # HTML/CSS/JS chat interface
├── .env              # API keys
└── requirements.txt  # Python dependencies
```

## Tech Stack
- **Backend**: FastAPI + Uvicorn
- **STT**: Groq Whisper
- **LLM**: Google Gemini
- **RAG**: ChromaDB
- **Frontend**: Vanilla HTML/CSS/JS
