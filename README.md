# Speech-to-Text Playground

Local FastAPI endpoint to compare Whisper large-v3-turbo and Qwen3-ASR with streamed text output.

## Install and run

Install the project dependencies with [uv](https://docs.astral.sh/uv/). On Windows and Linux, `uv sync` installs the locked PyTorch CUDA 12.8 build; on macOS it uses the PyPI build.

```bash
uv sync
uv run uvicorn app.main:app --reload
```

Configuration is read from process environment variables and, when present, `.env` in the process working directory. Process environment values take precedence. Copy `.env.example` to `.env`, set a long random `STT_API_KEY`, and start the server from the repository root so the default dotenv path resolves correctly. Keep `.env` private; it is ignored by Git.

CUDA inference is selected automatically when available. Override the device with `DEVICE` (for example, set it to `cpu` to force CPU inference). The CUDA PyTorch wheel includes its runtime libraries; only a compatible NVIDIA driver is needed to run it.

The first request for each model downloads its Hugging Face weights. The Qwen checkpoint defaults to `Qwen/Qwen3-ASR-0.6B-hf`; both models use substantial memory. CPU inference is supported but may be slow.

## Request

The transcription endpoint requires the configured `STT_API_KEY` in the `X-API-Key` header; requests are rejected if the client key is missing or invalid, and protected requests fail with `503` if the server key is not configured. Do not commit or expose the key in client-side code. Alternatively to `.env`, set the variable in the server process environment.

```bash
# Optional: set this instead of configuring STT_API_KEY in .env
export STT_API_KEY='replace-with-a-secret'
uv run uvicorn app.main:app --reload

curl -N -X POST http://127.0.0.1:8000/api/v1/audio/transcriptions \
  -H "X-API-Key: $STT_API_KEY" \
  -F 'model=whisper-large-v3-turbo' \
  -F 'file=@voice.wav;type=audio/wav'
```

The public `GET /health` endpoint returns `{"status":"ok"}` for liveness checks and does not require an API key.

The default model is `qwen3-asr`; pass `model=whisper-large-v3-turbo` to select Whisper instead. Supported types: WAV, MP3, FLAC, OGG, and WebM when libsndfile can decode the file. Audio must be mono/stereo and at most 48 kHz. The default upload limit is 25 MiB and the maximum duration is 300 seconds; configure with `MAX_UPLOAD_BYTES` and `MAX_AUDIO_DURATION_SECONDS`. Override model repositories with `WHISPER_MODEL_ID` or `QWEN_MODEL_ID`, or force a device using `DEVICE` (default `auto`).

## Stream format

Response content type is `text/event-stream`. Each decoded text chunk is a `segment` event; successful streams end with `done`. Failures after response streaming begins are reported as `error` events.

```text
event: segment
data: {"text":"Hello ","model":"whisper-large-v3-turbo"}

event: done
data: {"model":"whisper-large-v3-turbo"}
```

The uploaded recording is transcribed in full; only generated text is streamed. These are printable text chunks, not guaranteed individual tokenizer IDs or realtime microphone transcription. Since this is a multipart POST, use `curl -N` or a `fetch` streaming client rather than browser `EventSource`.
