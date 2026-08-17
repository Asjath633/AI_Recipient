"""
Speech-to-Text service using Groq Whisper Large V3 Turbo.
Transcribes uploaded audio files into text.
"""

from groq import Groq
from fastapi import UploadFile
from config import GROQ_API_KEY, WHISPER_MODEL
import logging
import os
import time
import io
import os

# Add FFmpeg to PATH dynamically so it works even without a terminal restart
FFMPEG_PATH = r"C:\Users\This PC\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin"
if FFMPEG_PATH not in os.environ.get("PATH", ""):
    os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + FFMPEG_PATH

from pydub import AudioSegment
from pydub.utils import get_prober_name
AudioSegment.converter = os.path.join(FFMPEG_PATH, "ffmpeg.exe")
AudioSegment.ffprobe = os.path.join(FFMPEG_PATH, "ffprobe.exe")

logger = logging.getLogger("CampusVoice")

# Directory to save incoming audio for debugging
TMP_AUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "tmp_audio")
os.makedirs(TMP_AUDIO_DIR, exist_ok=True)

client = Groq(api_key=GROQ_API_KEY)


def preprocess_audio_bytes(raw_bytes: bytes, filename: str) -> bytes:
    """Convert audio to 16kHz mono WAV and normalize volume."""
    try:
        file_like = io.BytesIO(raw_bytes)
        # pydub will use ffmpeg to decode many formats (webm, mp3, wav)
        audio = AudioSegment.from_file(file_like)
        
        logger.info(f"[STT] Audio loaded: {len(audio)} ms, dBFS: {audio.dBFS}")
        
        if len(audio) == 0 or audio.dBFS == float('-inf'):
            logger.warning("[STT] Audio is completely silent or empty!")
        
        # Resample to 16kHz and mono
        audio = audio.set_frame_rate(16000).set_channels(1)
        
        # Only normalize if the audio is not completely silent
        if audio.dBFS != float('-inf'):
            change_in_dBFS = -20.0 - audio.dBFS
            audio = audio.apply_gain(change_in_dBFS)

        out_buf = io.BytesIO()
        audio.export(out_buf, format="wav")
        out_buf.seek(0)
        return out_buf.read()
    except Exception as e:
        logger.error(f"[STT] Preprocessing failed: {e}")
        # Fall back to raw bytes if preprocessing fails
        return raw_bytes


async def transcribe_audio(audio_file: UploadFile) -> str:
    """
    Transcribe an uploaded audio file using Groq Whisper Large V3 Turbo.

    Args:
        audio_file: The uploaded audio file (WAV, WebM, MP3, etc.)

    Returns:
        The transcribed text string.
    """
    audio_bytes = await audio_file.read()

    # Save the raw audio to disk for later inspection when transcripts look wrong
    try:
        ts = int(time.time() * 1000)
        safe_name = f"{ts}_{os.path.basename(audio_file.filename)}"
        path = os.path.join(TMP_AUDIO_DIR, safe_name)
        with open(path, "wb") as f:
            f.write(audio_bytes)
        logger.info(f"[STT] Saved incoming audio for debugging: {path}")
    except Exception as e:
        logger.error(f"[STT] Failed to save incoming audio: {e}")

    # Preprocess audio (resample, mono, normalize) and save preprocessed copy
    preprocessed = preprocess_audio_bytes(audio_bytes, audio_file.filename)
    try:
        pre_name = f"{ts}_preprocessed.wav"
        pre_path = os.path.join(TMP_AUDIO_DIR, pre_name)
        with open(pre_path, "wb") as pf:
            pf.write(preprocessed)
        logger.info(f"[STT] Saved preprocessed audio: {pre_path}")
    except Exception as e:
        logger.error(f"[STT] Failed to save preprocessed audio: {e}")

    transcription = client.audio.transcriptions.create(
        model=WHISPER_MODEL,
        file=(os.path.basename(pre_name), preprocessed),
        language="en",
        prompt="Please accurately transcribe the following speech. Do not add any text that is not spoken.",
        temperature=0.0,
    )

    # Log detailed transcription object for debugging mis-transcriptions
    try:
        logger.info(f"[STT] Transcription raw: {transcription}")
    except Exception:
        logger.info("[STT] Transcription received (could not stringify object).")

    # Some providers include confidence or alternatives; return best effort
    if hasattr(transcription, "text"):
        text = transcription.text
    elif isinstance(transcription, dict):
        text = transcription.get("text")
    else:
        text = None

    if text:
        return text.strip()

    return ""
