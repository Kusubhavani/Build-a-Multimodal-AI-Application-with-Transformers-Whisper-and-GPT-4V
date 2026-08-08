"""
Speech-to-Text integration (OpenAI Whisper, run locally).

Whisper's Python API requires a file path rather than raw bytes, so the
incoming UploadFile bytes are written to a temporary file, transcribed, and
the temp file is always cleaned up afterward - even on failure.
"""
import logging
import os
import tempfile

from src.core.config import settings
from src.core.exceptions import ModelInferenceError

logger = logging.getLogger(__name__)

_model = None


def _load_model():
    global _model
    if _model is None:
        import whisper

        logger.info("Loading Whisper model: %s", settings.WHISPER_MODEL_SIZE)
        _model = whisper.load_model(settings.WHISPER_MODEL_SIZE)
    return _model


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """
    Transcribe spoken audio into text.

    This is a blocking, CPU/GPU-bound call and must always be invoked via a
    threadpool (see src/main.py) from async endpoints so it never blocks
    FastAPI's event loop.
    """
    tmp_path = None
    try:
        model = _load_model()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        result = model.transcribe(tmp_path)
        return (result.get("text") or "").strip()
    except ModelInferenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a clean 502 upstream
        logger.exception("Audio transcription failed")
        raise ModelInferenceError(f"Audio transcription failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
