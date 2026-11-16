from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    WHISPER_MODEL_ID: str = "openai/whisper-large-v3-turbo"
    QWEN_MODEL_ID: str = "Qwen/Qwen3-ASR-0.6B-hf"
    MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
    MAX_AUDIO_DURATION_SECONDS: int = 300
    DEVICE: str = "auto"
    STT_API_KEY: SecretStr = SecretStr("")


def get_settings() -> Settings:
    return Settings()
