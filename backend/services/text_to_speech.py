"""
Text-to-Speech service using ElevenLabs API.
Converts AI response text into natural-sounding speech audio.
"""

import base64
import logging
import httpx
import io
import asyncio
from gtts import gTTS
from config import ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID, ELEVENLABS_MODEL

ELEVENLABS_TTS_URL = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"


logger = logging.getLogger("CampusVoice")


async def synthesize_speech(text: str) -> str:
    """
    Convert text to speech using ElevenLabs API.

    Args:
        text: The text to convert to speech.

    Returns:
        Base64-encoded audio string (mp3 format).
    """
    headers = {
        "Accept": "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key": ELEVENLABS_API_KEY,
    }

    payload = {
        "text": text,
        "model_id": ELEVENLABS_MODEL,
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": True,
        },
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                ELEVENLABS_TTS_URL,
                json=payload,
                headers=headers,
                timeout=30.0,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            resp = exc.response
            body = None
            try:
                body = resp.text
            except Exception:
                body = "<could not read response body>"
            logger.error(f"[TTS] ElevenLabs error {resp.status_code}: {body}")
            # Try a free fallback TTS (gTTS) when ElevenLabs is unavailable or restricted
            try:
                logger.info("[TTS] Attempting fallback to gTTS...")
                def _gtts_sync(t: str) -> str:
                    buf = io.BytesIO()
                    tts = gTTS(text=t, lang="en")
                    tts.write_to_fp(buf)
                    buf.seek(0)
                    return base64.b64encode(buf.read()).decode("utf-8")

                audio_base64 = await asyncio.to_thread(_gtts_sync, text)
                logger.info("[TTS] Fallback gTTS succeeded.")
                return audio_base64
            except Exception as fallback_exc:
                logger.error(f"[TTS] gTTS fallback failed: {fallback_exc}")
                raise Exception(f"ElevenLabs TTS error {resp.status_code}: {body}") from exc

    # Return base64-encoded audio for easy frontend consumption
    audio_base64 = base64.b64encode(response.content).decode("utf-8")
    return audio_base64
