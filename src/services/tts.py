"""
Optional Text-to-Speech output (bonus requirement).

Converts the LLM's final text response back into spoken audio using gTTS,
and returns it as a base64-encoded MP3 string so it can travel inside a
plain JSON response body alongside the text.
"""
import base64
import io
import logging

from src.core.exceptions import ModelInferenceError

logger = logging.getLogger(__name__)


def synthesize_speech(text: str) -> str:
    """
    Blocking call - must be invoked via a threadpool from async endpoints.
    Returns base64-encoded MP3 audio bytes.
    """
    try:
        from gtts import gTTS

        buffer = io.BytesIO()
        gTTS(text=text, lang="en").write_to_fp(buffer)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")
    except ModelInferenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a clean 502 upstream
        logger.exception("Text-to-speech synthesis failed")
        raise ModelInferenceError(f"Text-to-speech failed: {exc}") from exc
