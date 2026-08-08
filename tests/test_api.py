"""
Test suite for the multimodal API.

Heavy model calls (BLIP, Whisper, the Groq LLM, gTTS) are monkeypatched so
the suite runs in seconds with no network access and no model downloads,
while still exercising the real FastAPI routing, validation, and fusion
logic end-to-end.
"""
import io
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient

from src.main import app
from src.services import audio, llm, tts, vision

client = TestClient(app)


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_process_with_no_input_returns_400():
    resp = client.post("/api/v1/process")
    assert resp.status_code == 400
    assert "detail" in resp.json()


def test_analyze_image_rejects_non_image_file():
    fake_file = ("notanimage.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")
    resp = client.post("/api/v1/analyze/image", files={"image_file": fake_file})
    assert resp.status_code == 415
    assert "detail" in resp.json()


def test_analyze_audio_rejects_non_audio_file():
    fake_file = ("notaudio.txt", io.BytesIO(b"hello"), "text/plain")
    resp = client.post("/api/v1/analyze/audio", files={"audio_file": fake_file})
    assert resp.status_code == 415
    assert "detail" in resp.json()


def test_process_rejects_disguised_file(monkeypatch):
    fake_file = ("image.png", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf")
    resp = client.post(
        "/api/v1/process",
        data={"text_input": "hi"},
        files={"image_file": fake_file},
    )
    assert resp.status_code == 415


def test_analyze_image_success(monkeypatch):
    monkeypatch.setattr(vision, "analyze_image", lambda image_bytes: "a fake caption")
    fake_file = ("cat.png", io.BytesIO(b"\x89PNG\r\n\x1a\n"), "image/png")
    resp = client.post("/api/v1/analyze/image", files={"image_file": fake_file})
    assert resp.status_code == 200
    assert resp.json() == {"caption": "a fake caption"}


def test_analyze_audio_success(monkeypatch):
    monkeypatch.setattr(
        audio, "transcribe_audio", lambda audio_bytes, suffix=".wav": "a fake transcript"
    )
    fake_file = ("clip.wav", io.BytesIO(b"RIFF....WAVEfmt "), "audio/wav")
    resp = client.post("/api/v1/analyze/audio", files={"audio_file": fake_file})
    assert resp.status_code == 200
    assert resp.json() == {"transcript": "a fake transcript"}


def test_process_text_only(monkeypatch):
    async def fake_generate_response(prompt):
        assert "hello there" in prompt
        return "a fake llm reply"

    monkeypatch.setattr(llm, "generate_response", fake_generate_response)

    resp = client.post("/api/v1/process", data={"text_input": "hello there"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "a fake llm reply"
    assert body["context_used"] == ["text"]


def test_process_image_and_text(monkeypatch):
    monkeypatch.setattr(vision, "analyze_image", lambda image_bytes: "a dog on a beach")

    async def fake_generate_response(prompt):
        assert "dog on a beach" in prompt
        return "That's a lovely dog!"

    monkeypatch.setattr(llm, "generate_response", fake_generate_response)

    fake_file = ("dog.jpg", io.BytesIO(b"\xff\xd8\xff\xe0"), "image/jpeg")
    resp = client.post(
        "/api/v1/process",
        data={"text_input": "what is this?"},
        files={"image_file": fake_file},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["context_used"]) == {"image", "text"}
    assert body["response"] == "That's a lovely dog!"


def test_process_audio_and_text(monkeypatch):
    monkeypatch.setattr(
        audio, "transcribe_audio", lambda audio_bytes, suffix=".wav": "play some music"
    )

    async def fake_generate_response(prompt):
        assert "play some music" in prompt
        return "Sure, here's a playlist."

    monkeypatch.setattr(llm, "generate_response", fake_generate_response)

    fake_file = ("voice.mp3", io.BytesIO(b"ID3fake"), "audio/mpeg")
    resp = client.post(
        "/api/v1/process",
        data={"text_input": "for my commute"},
        files={"audio_file": fake_file},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["context_used"]) == {"audio", "text"}


def test_process_image_and_audio_no_text_with_tts(monkeypatch):
    monkeypatch.setattr(
        vision, "analyze_image", lambda image_bytes: "a broken bicycle chain on a derailleur"
    )
    monkeypatch.setattr(
        audio, "transcribe_audio", lambda audio_bytes, suffix=".wav": "how do I fix this?"
    )

    async def fake_generate_response(prompt):
        assert "broken bicycle chain" in prompt
        assert "how do I fix this?" in prompt
        return "Here's how to fix a bicycle chain..."

    monkeypatch.setattr(llm, "generate_response", fake_generate_response)
    monkeypatch.setattr(tts, "synthesize_speech", lambda text: "ZmFrZWF1ZGlv")

    img = ("bike.png", io.BytesIO(b"\x89PNG\r\n\x1a\n"), "image/png")
    aud = ("voice.wav", io.BytesIO(b"RIFF....WAVEfmt "), "audio/wav")
    resp = client.post(
        "/api/v1/process",
        data={"generate_audio": "true"},
        files={"image_file": img, "audio_file": aud},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["context_used"]) == {"image", "audio"}
    assert body["audio_output"] == "ZmFrZWF1ZGlv"
