# Multimodal AI Application

A FastAPI backend that ingests **text, image, and audio** inputs, processes
each through a specialized model, and fuses the results into one coherent,
context-aware response using an LLM.

- **Vision:** BLIP (`Salesforce/blip-image-captioning-base`) generates a
  descriptive caption for uploaded images.
- **Speech-to-Text:** OpenAI Whisper (run locally) transcribes uploaded
  audio.
- **Reasoning:** Groq-hosted Llama 3.3 (OpenAI-compatible chat completions
  API) fuses the extracted context into a final answer.
- **Text-to-Speech (bonus):** gTTS converts the final answer back into
  speech, returned as base64-encoded audio.

## Architecture

```
Client
  │  multipart/form-data (text_input, image_file, audio_file)
  ▼
FastAPI (src/main.py)  ── input validation & routing
  │
  ├── src/services/vision.py   (BLIP)     ─┐
  ├── src/services/audio.py    (Whisper)   ├─ Modality Processing (parallel-capable, independent)
  │                                        ─┘
  ▼
src/services/fusion.py   ── builds one structured prompt from whatever
                             modalities were actually provided (late fusion)
  ▼
src/services/llm.py      ── sends the fused prompt to the reasoning LLM
  ▼
src/services/tts.py      ── optional: converts the answer back to speech
  ▼
JSON response
```

Each layer (ingestion, preprocessing, inference, fusion, output) is a
separate module, so any model can be swapped independently - e.g.
replacing Whisper with a hosted STT API only requires editing
`src/services/audio.py`.

## Project Structure

```
project-root/
├── src/
│   ├── main.py                # FastAPI app and route definitions
│   ├── core/
│   │   ├── config.py          # Environment variables and app configuration
│   │   └── exceptions.py      # Custom HTTP error types
│   ├── models/
│   │   └── schemas.py         # Pydantic request/response models
│   └── services/
│       ├── vision.py          # BLIP integration
│       ├── audio.py           # Whisper integration
│       ├── fusion.py          # Prompt building / late-fusion logic
│       ├── llm.py             # Groq LLM gateway
│       └── tts.py             # Optional text-to-speech
├── tests/
│   └── test_api.py            # Pytest suite (models mocked, runs in seconds)
├── .env.example                # Template for environment variables
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup

### 1. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set `GROQ_API_KEY` (a free key is available at
https://console.groq.com). Everything else has sensible defaults.

### 2. Run with Docker (recommended)

```bash
docker-compose up -d --build
```

The API will be available at `http://localhost:8000`. Interactive docs
(Swagger UI) are at `http://localhost:8000/docs`.

> First startup downloads the BLIP and Whisper model weights (a few hundred
> MB), so the first request to `/api/v1/analyze/image` or
> `/api/v1/analyze/audio` may take a minute. Weights are cached in a Docker
> volume, so subsequent restarts are fast.

### 3. Run locally without Docker (optional)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
# ffmpeg must be installed on your system for Whisper (e.g. `apt install ffmpeg`
# or `brew install ffmpeg`)
uvicorn src.main:app --reload --port 8000
```

## API Reference

### `GET /health`
```json
{ "status": "ok" }
```

### `POST /api/v1/analyze/image`
`multipart/form-data` with field `image_file` (JPEG/PNG).
```json
{ "caption": "a dog playing on a beach" }
```

### `POST /api/v1/analyze/audio`
`multipart/form-data` with field `audio_file` (MP3/WAV/OGG/M4A).
```json
{ "transcript": "how do I fix this bicycle chain?" }
```

### `POST /api/v1/process`
`multipart/form-data` with any combination of:
- `text_input` (string, optional)
- `image_file` (file, optional)
- `audio_file` (file, optional)
- `generate_audio` (bool, optional) — also return a spoken version of the answer

At least one of `text_input` / `image_file` / `audio_file` is required.

```json
{
  "response": "That looks like a derailleur issue - here's how to fix it...",
  "context_used": ["image", "audio"],
  "audio_output": "base64-encoded-mp3-optional"
}
```

Unsupported file types on any endpoint return `415 Unsupported Media Type`
with a `detail` string. An empty `/api/v1/process` request returns
`400 Bad Request`.

## Testing

```bash
pip install -r requirements.txt
pytest -v
```

Tests mock the BLIP, Whisper, LLM, and TTS calls, so the suite runs in
seconds without downloading any models or making network calls, while still
exercising real FastAPI routing, file-type validation, and the fusion logic
end-to-end.

## Design Notes

- **Async event loop safety:** BLIP and Whisper inference are CPU/GPU-bound
  blocking calls. Every endpoint that touches them is `async def` but wraps
  the actual model call in `starlette.concurrency.run_in_threadpool`, so a
  slow inference never freezes the server for other concurrent requests.
  The LLM call uses `httpx.AsyncClient` directly since it's I/O-bound.
- **Single source of truth:** there is exactly one web framework (FastAPI)
  and one set of service modules - no duplicate/dead code paths.
- **Graceful failure:** missing/invalid files return `415`, missing input
  returns `400`, and any unexpected exception is caught by a global handler
  and returned as a `500` with a JSON `detail` body instead of a raw crash.
- **Temp file cleanup:** audio bytes are written to a temp file (required
  by the Whisper API) inside a `try/finally` that always removes it.
