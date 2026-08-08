"""
LLM Gateway - the "brain" of the application.

Sends the fused, unified prompt to a reasoning LLM (Groq-hosted Llama 3.3 by
default, OpenAI-compatible chat completions API) and returns the generated
text response. Uses httpx.AsyncClient so this call never blocks the event
loop, unlike the vision/audio services which are CPU-bound and require a
threadpool instead.
"""
import logging

import httpx

from src.core.config import settings
from src.core.exceptions import ModelInferenceError

logger = logging.getLogger(__name__)


async def generate_response(prompt: str) -> str:
    if not settings.GROQ_API_KEY:
        raise ModelInferenceError(
            "GROQ_API_KEY is not configured. Add it to your .env file "
            "(see .env.example) to enable the reasoning LLM. Free keys are "
            "available at https://console.groq.com."
        )

    headers = {
        "Authorization": f"Bearer {settings.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.GROQ_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful multimodal assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": 512,
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(settings.GROQ_API_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
    except httpx.HTTPStatusError as exc:
        logger.exception("LLM API returned an error status")
        raise ModelInferenceError(f"LLM request failed: {exc.response.text}") from exc
    except ModelInferenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a clean 502 upstream
        logger.exception("LLM request failed")
        raise ModelInferenceError(f"LLM request failed: {exc}") from exc
