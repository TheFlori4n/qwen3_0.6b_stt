import asyncio
import io
import json
import threading
from collections.abc import AsyncIterator

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app.core.config import get_settings
settings = get_settings()
MODEL_IDS = {
    "whisper-large-v3-turbo": settings.WHISPER_MODEL_ID,
    "qwen3-asr": settings.QWEN_MODEL_ID,
}


def format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


def decode_audio(data: bytes, max_duration_seconds: int) -> tuple[np.ndarray, int]:
    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            sample_rate = source.samplerate
            if source.frames == 0 or sample_rate <= 0:
                raise ValueError("Audio file is empty")
            if source.channels > 2 or sample_rate > 48000:
                raise ValueError("Audio format exceeds the supported channel or sample-rate limit")
            max_frames = int(max_duration_seconds * sample_rate)
            if source.frames > max_frames:
                raise ValueError("Audio duration exceeds the configured limit")
            audio = source.read(frames=max_frames + 1, dtype="float32", always_2d=True)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Invalid or unsupported audio file") from exc
    if len(audio) > max_frames:
        raise ValueError("Audio duration exceeds the configured limit")
    if audio.size == 0:
        raise ValueError("Audio file is empty")
    mono = audio.mean(axis=1)
    if sample_rate != 16000:
        divisor = np.gcd(sample_rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, sample_rate // divisor).astype(np.float32)
        sample_rate = 16000
    return mono, sample_rate


class SpeechService:
    def __init__(self):
        self._models = {}
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def _load(self, model_name):
        with self._load_lock:
            if model_name not in self._models:
                import torch
                from transformers import AutoProcessor

                model_id = MODEL_IDS[model_name]
                processor = AutoProcessor.from_pretrained(model_id)
                device_map = "auto" if settings.DEVICE == "auto" else settings.DEVICE
                if model_name == "whisper-large-v3-turbo":
                    from transformers import AutoModelForSpeechSeq2Seq

                    model = AutoModelForSpeechSeq2Seq.from_pretrained(
                        model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                        low_cpu_mem_usage=True, use_safetensors=True, device_map=device_map,
                    )
                else:
                    from transformers import AutoModelForMultimodalLM

                    model = AutoModelForMultimodalLM.from_pretrained(model_id, device_map=device_map)
                model.eval()
                self._models[model_name] = (processor, model, torch)
            return self._models[model_name]

    async def stream(
        self, waveform: np.ndarray, sample_rate: int, model_name: str
    ) -> AsyncIterator[str]:
        processor, model, torch = await asyncio.to_thread(self._load, model_name)
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_error = []

        def generate():
            try:
                if model_name == "whisper-large-v3-turbo":
                    inputs = processor(waveform, sampling_rate=sample_rate, return_tensors="pt")
                    inputs = inputs.to(model.device, dtype=model.dtype)
                    kwargs = {**inputs, "streamer": streamer, "max_new_tokens": 256}
                else:
                    inputs = processor.apply_transcription_request(audio=waveform)
                    inputs = inputs.to(model.device, dtype=model.dtype)
                    kwargs = {**inputs, "streamer": streamer, "max_new_tokens": 256}
                with self._inference_lock, torch.inference_mode():
                    model.generate(**kwargs)
            except Exception as exc:
                generation_error.append(exc)
                streamer.end()

        worker = threading.Thread(target=generate, daemon=True)
        worker.start()
        iterator = iter(streamer)
        while True:
            fragment = await asyncio.to_thread(next, iterator, None)
            if fragment is None:
                break
            if fragment:
                yield fragment
        await asyncio.to_thread(worker.join)
        if generation_error:
            raise RuntimeError("Speech transcription failed") from generation_error[0]
