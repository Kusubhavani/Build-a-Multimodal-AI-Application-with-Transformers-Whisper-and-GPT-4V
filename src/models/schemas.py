"""Pydantic models for request/response validation."""
from typing import List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class CaptionResponse(BaseModel):
    caption: str


class TranscriptResponse(BaseModel):
    transcript: str


class ProcessResponse(BaseModel):
    response: str
    context_used: List[str]
    audio_output: Optional[str] = None
