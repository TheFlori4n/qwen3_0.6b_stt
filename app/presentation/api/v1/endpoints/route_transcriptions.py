import asyncio
import time
from enum import StrEnum

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.infrastructure.speech import MODEL_IDS, SpeechService, decode_audio, format_sse

class ModelName(StrEnum):
    WHISPER = "whisper-large-v3-turbo"
    QWEN = "qwen3-asr"


router = APIRouter()
_service = SpeechService()



@router.post("/audio/transcriptions", response_class=StreamingResponse)
async def transcribe(
    file: UploadFile = File(...),
    model: ModelName = Form(ModelName.QWEN),
):
    started_at = time.perf_counter()
    settings = get_settings()
    model_name = model.value
    if model_name not in MODEL_IDS:
        raise HTTPException(status_code=422, detail="Unsupported model")
    try:
        audio = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if not audio:
        raise HTTPException(status_code=400, detail="Audio file is empty")
    if len(audio) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the upload limit")
    try:
        waveform, sample_rate = await asyncio.to_thread(
            decode_audio, audio, settings.MAX_AUDIO_DURATION_SECONDS
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def events():
        try:
            async for fragment in _service.stream(waveform, sample_rate, model_name):
                yield format_sse("segment", {"text": fragment, "model": model_name})
            duration_ms = round((time.perf_counter() - started_at) * 1000)
            yield format_sse("done", {"model": model_name, "duration_ms": duration_ms})
        except Exception:
            yield format_sse("error", {"code": "transcription_failed", "message": "Transcription failed"})

    return StreamingResponse(
        events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
