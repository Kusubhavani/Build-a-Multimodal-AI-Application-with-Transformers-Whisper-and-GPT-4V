"""
Environment variables and application configuration.
Centralizing config here means every service reads settings the same way,
and swapping models/providers only requires editing this file (or .env).
"""
import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- Reasoning LLM (Groq-hosted Llama 3.3) ---
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GROQ_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"

    # --- Speech-to-Text (local Whisper) ---
    WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "base")

    # --- Vision-Language captioning (local BLIP) ---
    BLIP_MODEL_NAME: str = os.getenv(
        "BLIP_MODEL_NAME", "Salesforce/blip-image-captioning-base"
    )

    # --- Upload limits ---
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "15"))
    MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024

    # --- Allowed file types ---
    ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png"}
    ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    ALLOWED_AUDIO_TYPES = {
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/webm",
        "audio/ogg",
        "audio/m4a",
        "audio/x-m4a",
        "audio/mp4",
    }
    ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".webm", ".ogg", ".m4a"}


settings = Settings()
