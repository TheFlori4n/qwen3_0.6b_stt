import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.infrastructure.speech import decode_audio, format_sse


TRANSCRIPTIONS_PATH = "/api/v1/audio/transcriptions"


def test_health_endpoint_is_public():
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200


@pytest.mark.parametrize("api_key", [None, "wrong-key"])
def test_transcription_endpoint_rejects_missing_or_incorrect_api_key(
    monkeypatch, api_key
):
    monkeypatch.setenv("STT_API_KEY", "correct-key")
    client = TestClient(create_app())
    headers = {} if api_key is None else {"X-API-Key": api_key}

    response = client.post(TRANSCRIPTIONS_PATH, headers=headers)

    assert response.status_code == 401


def test_transcription_endpoint_fails_closed_when_api_key_is_unset(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "")
    client = TestClient(create_app())

    response = client.post(
        TRANSCRIPTIONS_PATH,
        headers={"X-API-Key": "any-key"},
    )

    assert response.status_code == 503


def test_sse_event_uses_json_payload():
    assert format_sse("segment", {"text": "hello"}) == (
        'event: segment\ndata: {"text":"hello"}\n\n'
    )


def test_decode_audio_rejects_invalid_bytes():
    with pytest.raises(ValueError, match="audio"):
        decode_audio(b"not an audio file", max_duration_seconds=10)


def test_decode_audio_reads_wav_and_enforces_duration(monkeypatch):
    import soundfile as sf

    wav = io.BytesIO()
    sf.write(wav, np.zeros(800, dtype=np.float32), 8000, format="WAV")
    audio, sample_rate = decode_audio(wav.getvalue(), max_duration_seconds=1)
    assert len(audio) == 1600
    assert sample_rate == 16000

    def fail_if_decoded(*args, **kwargs):
        pytest.fail("over-duration audio should be rejected before decoding")

    monkeypatch.setattr(sf.SoundFile, "read", fail_if_decoded)
    with pytest.raises(ValueError, match="duration"):
        decode_audio(wav.getvalue(), max_duration_seconds=0.05)


def test_transcription_endpoint_defaults_to_qwen_and_streams_segments(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "correct-key")
    import soundfile as sf

    audio_file = io.BytesIO()
    sf.write(audio_file, np.zeros(800, dtype=np.float32), 8000, format="WAV")

    class FakeSpeechService:
        async def stream(self, waveform, sample_rate, model_name):
            assert len(waveform) == 1600
            assert sample_rate == 16000
            assert model_name == "qwen3-asr"
            yield "Xin "
            yield "chao"

    monkeypatch.setattr("app.presentation.api.v1.endpoints.route_transcriptions._service", FakeSpeechService())
    client = TestClient(create_app())
    response = client.post(
        TRANSCRIPTIONS_PATH,
        headers={"X-API-Key": "correct-key"},
        data={},
        files={"file": ("voice.wav", audio_file.getvalue(), "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert 'event: segment\ndata: {"text":"Xin ","model":"qwen3-asr"}' in response.text
    assert 'event: done\ndata: {"model":"qwen3-asr","duration_ms":' in response.text


def test_transcription_endpoint_rejects_unknown_model(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "correct-key")
    client = TestClient(create_app())
    response = client.post(
        TRANSCRIPTIONS_PATH,
        headers={"X-API-Key": "correct-key"},
        data={"model": "custom-model"},
        files={"file": ("voice.wav", b"data", "audio/wav")},
    )
    assert response.status_code == 422


def test_transcription_endpoint_rejects_empty_audio(monkeypatch):
    monkeypatch.setenv("STT_API_KEY", "correct-key")
    client = TestClient(create_app())
    response = client.post(
        TRANSCRIPTIONS_PATH,
        headers={"X-API-Key": "correct-key"},
        data={"model": "whisper-large-v3-turbo"},
        files={"file": ("voice.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400
