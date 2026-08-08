"""
Custom exceptions mapped to specific HTTP status codes so every part of the
app raises errors consistently and the client always gets a JSON body with
a `detail` key describing what went wrong.
"""
from fastapi import HTTPException, status


class UnsupportedMediaTypeError(HTTPException):
    """Raised when an uploaded file's type is not supported (415)."""

    def __init__(self, detail: str):
        super().__init__(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=detail)


class InvalidRequestError(HTTPException):
    """Raised for malformed or incomplete requests (400)."""

    def __init__(self, detail: str):
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


class ModelInferenceError(HTTPException):
    """Raised when an upstream model (vision/audio/LLM/TTS) fails (502)."""

    def __init__(self, detail: str):
        super().__init__(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)
