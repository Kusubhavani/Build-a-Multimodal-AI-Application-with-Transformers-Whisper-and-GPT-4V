"""
FastAPI application entry point.

Endpoints:
  GET  /health                  - liveness/readiness check
  POST /api/v1/analyze/image    - standalone vision captioning (BLIP)
  POST /api/v1/analyze/audio    - standalone speech-to-text (Whisper)
  POST /api/v1/process          - full multimodal fusion pipeline

Architecture: ingestion (this file) -> preprocessing/inference
(src/services/vision.py, audio.py) -> fusion (src/services/fusion.py) ->
reasoning (src/services/llm.py) -> optional output generation
(src/services/tts.py). Each layer is independently swappable.
"""
import logging
from typing import List, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.core.config import settings
from src.core.exceptions import InvalidRequestError, UnsupportedMediaTypeError
from src.models.schemas import (
    CaptionResponse,
    HealthResponse,
    ProcessResponse,
    TranscriptResponse,
)
from src.services import audio, fusion, llm, tts, vision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("multimodal-api")

app = FastAPI(
    title="Multimodal AI Application",
    description=(
        "Processes and synthesizes text, image, and audio inputs by fusing "
        "BLIP (vision), Whisper (speech-to-text), and an LLM (reasoning) "
        "into a single API."
    ),
    version="1.0.0",
)


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------
# Content-types that tell us nothing (browsers/clients often send these for
# generic uploads) - safe to fall back to extension-sniffing only in this case.
_GENERIC_CONTENT_TYPES = {"", "application/octet-stream", "binary/octet-stream"}


def _validate_image(image_file: UploadFile) -> None:
    content_type = (image_file.content_type or "").lower()
    filename = (image_file.filename or "").lower()
    ext_ok = any(filename.endswith(ext) for ext in settings.ALLOWED_IMAGE_EXTENSIONS)

    if content_type in _GENERIC_CONTENT_TYPES:
        # No trustworthy MIME type provided - fall back to extension check.
        ok = ext_ok
    else:
        # A specific MIME type was declared - it must match, regardless of
        # what the filename claims. This is what catches a .pdf disguised
        # with a ".png" filename (content_type=application/pdf, ext=.png).
        ok = content_type in settings.ALLOWED_IMAGE_TYPES

    if not ok:
        raise UnsupportedMediaTypeError(
            f"Unsupported image type '{content_type or 'unknown'}' for file "
            f"'{image_file.filename}'. Allowed formats: JPEG, PNG."
        )


def _validate_audio(audio_file: UploadFile) -> None:
    content_type = (audio_file.content_type or "").lower()
    filename = (audio_file.filename or "").lower()
    ext_ok = any(filename.endswith(ext) for ext in settings.ALLOWED_AUDIO_EXTENSIONS)

    if content_type in _GENERIC_CONTENT_TYPES:
        ok = ext_ok
    else:
        ok = content_type in settings.ALLOWED_AUDIO_TYPES

    if not ok:
        raise UnsupportedMediaTypeError(
            f"Unsupported audio type '{content_type or 'unknown'}' for file "
            f"'{audio_file.filename}'. Allowed formats: MP3, WAV, OGG, M4A, WEBM."
        )


async def _read_and_check_size(upload: UploadFile) -> bytes:
    data = await upload.read()
    if len(data) > settings.MAX_FILE_SIZE_BYTES:
        raise InvalidRequestError(
            f"File '{upload.filename}' exceeds the maximum allowed size of "
            f"{settings.MAX_FILE_SIZE_MB}MB."
        )
    return data


def _suffix_for(filename: Optional[str]) -> str:
    if filename and "." in filename:
        return "." + filename.rsplit(".", 1)[-1]
    return ".wav"


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {"status": "ok"}


@app.post("/api/v1/analyze/image", response_model=CaptionResponse)
async def analyze_image_endpoint(image_file: UploadFile = File(...)):
    _validate_image(image_file)
    image_bytes = await _read_and_check_size(image_file)
    # CPU-bound BLIP inference -> run off the event loop
    caption = await run_in_threadpool(vision.analyze_image, image_bytes)
    return {"caption": caption}


@app.post("/api/v1/analyze/audio", response_model=TranscriptResponse)
async def analyze_audio_endpoint(audio_file: UploadFile = File(...)):
    _validate_audio(audio_file)
    audio_bytes = await _read_and_check_size(audio_file)
    suffix = _suffix_for(audio_file.filename)
    # CPU-bound Whisper inference -> run off the event loop
    transcript = await run_in_threadpool(audio.transcribe_audio, audio_bytes, suffix)
    return {"transcript": transcript}


@app.post("/api/v1/process", response_model=ProcessResponse)
async def process_multimodal_request(
    text_input: Optional[str] = Form(None),
    image_file: Optional[UploadFile] = File(None),
    audio_file: Optional[UploadFile] = File(None),
    generate_audio: Optional[bool] = Form(False),
):
    has_text = bool(text_input and text_input.strip())
    has_image = image_file is not None and bool(image_file.filename)
    has_audio = audio_file is not None and bool(audio_file.filename)

    if not (has_text or has_image or has_audio):
        raise InvalidRequestError(
            "At least one modality (text_input, image_file, or audio_file) "
            "must be provided."
        )

    context_used: List[str] = []
    image_caption: Optional[str] = None
    audio_transcript: Optional[str] = None

    # --- Modality Processing layer (independent, specialized models) ---
    if has_image:
        _validate_image(image_file)
        image_bytes = await _read_and_check_size(image_file)
        image_caption = await run_in_threadpool(vision.analyze_image, image_bytes)
        context_used.append("image")

    if has_audio:
        _validate_audio(audio_file)
        audio_bytes = await _read_and_check_size(audio_file)
        suffix = _suffix_for(audio_file.filename)
        audio_transcript = await run_in_threadpool(
            audio.transcribe_audio, audio_bytes, suffix
        )
        context_used.append("audio")

    if has_text:
        context_used.append("text")

    # --- Fusion & Reasoning layer ---
    prompt = fusion.build_fusion_prompt(
        text_input=text_input if has_text else None,
        image_context=image_caption,
        audio_transcript=audio_transcript,
    )
    response_text = await llm.generate_response(prompt)

    result = {"response": response_text, "context_used": context_used}

    # --- Optional Output Generation layer ---
    if generate_audio:
        audio_b64 = await run_in_threadpool(tts.synthesize_speech, response_text)
        result["audio_output"] = audio_b64

    return result


# --------------------------------------------------------------------------
# Global fallback error handler - guarantees the API never returns a bare
# 500 with no body, even for truly unexpected exceptions.
# --------------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception while processing %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})
