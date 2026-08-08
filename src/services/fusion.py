"""
Late-fusion prompt builder.

Each modality is processed independently by its own specialized model
(vision.py, audio.py). This module is the point where their outputs, plus
any raw text, are combined into a single structured prompt just before
being handed to the reasoning LLM (llm.py). Only modalities the user
actually provided are included in the prompt.
"""
from typing import Optional


def build_fusion_prompt(
    text_input: Optional[str] = None,
    image_context: Optional[str] = None,
    audio_transcript: Optional[str] = None,
) -> str:
    parts = [
        "You are a multimodal assistant. Below is context extracted from "
        "different input modalities (image, audio, and/or text) for a single "
        "user request. Combine all of it into one coherent, helpful answer. "
        "Do not mention that the input was split across modalities - just "
        "answer naturally, as if you experienced everything directly."
    ]

    if image_context:
        parts.append(f"Visual context (from an uploaded image): {image_context}")

    if audio_transcript:
        parts.append(f'Spoken input (transcribed from audio): "{audio_transcript}"')

    if text_input:
        parts.append(f'User\'s text message: "{text_input}"')

    if not any([image_context, audio_transcript, text_input]):
        parts.append("No additional context was provided.")

    parts.append("Respond directly to the user based on the context above.")
    return "\n\n".join(parts)
