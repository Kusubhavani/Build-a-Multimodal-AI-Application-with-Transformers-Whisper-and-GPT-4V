"""
Vision-Language Model integration (BLIP image captioning).

Extracts a high-level semantic caption from an uploaded image. The model is
loaded lazily on first use (and cached in the module) so app startup stays
fast and tests never need to download weights unless this function is
actually called.
"""
import io
import logging

from PIL import Image

from src.core.config import settings
from src.core.exceptions import ModelInferenceError

logger = logging.getLogger(__name__)

_processor = None
_model = None


def _load_model():
    global _processor, _model
    if _model is None:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        logger.info("Loading BLIP model: %s", settings.BLIP_MODEL_NAME)
        _processor = BlipProcessor.from_pretrained(settings.BLIP_MODEL_NAME)
        _model = BlipForConditionalGeneration.from_pretrained(settings.BLIP_MODEL_NAME)
    return _processor, _model


def analyze_image(image_bytes: bytes) -> str:
    """
    Generate a descriptive caption for an image using BLIP.

    This is a blocking, CPU/GPU-bound call and must always be invoked via a
    threadpool (see src/main.py) from async endpoints so it never blocks
    FastAPI's event loop.
    """
    try:
        processor, model = _load_model()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = processor(image, return_tensors="pt")
        output_ids = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()
    except ModelInferenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface as a clean 502 upstream
        logger.exception("Vision model inference failed")
        raise ModelInferenceError(f"Image analysis failed: {exc}") from exc
