from pydantic import SecretStr

from app.core.config import Settings


def test_settings_defaults_and_secret_type(monkeypatch):
    for name in (
        "WHISPER_MODEL_ID",
        "QWEN_MODEL_ID",
        "MAX_UPLOAD_BYTES",
        "MAX_AUDIO_DURATION_SECONDS",
        "DEVICE",
        "STT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.WHISPER_MODEL_ID == "openai/whisper-large-v3-turbo"
    assert settings.QWEN_MODEL_ID == "Qwen/Qwen3-ASR-0.6B-hf"
    assert settings.MAX_UPLOAD_BYTES == 25 * 1024 * 1024
    assert settings.MAX_AUDIO_DURATION_SECONDS == 300
    assert settings.DEVICE == "auto"
    assert isinstance(settings.STT_API_KEY, SecretStr)
    assert settings.STT_API_KEY.get_secret_value() == ""


def test_settings_load_values_from_dotenv(tmp_path, monkeypatch):
    for name in (
        "WHISPER_MODEL_ID",
        "QWEN_MODEL_ID",
        "MAX_UPLOAD_BYTES",
        "MAX_AUDIO_DURATION_SECONDS",
        "DEVICE",
        "STT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "WHISPER_MODEL_ID=test/whisper\n"
        "MAX_UPLOAD_BYTES=1024\n"
        "MAX_AUDIO_DURATION_SECONDS=42\n"
        "DEVICE=cpu\n"
        "STT_API_KEY=test-secret\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.WHISPER_MODEL_ID == "test/whisper"
    assert settings.MAX_UPLOAD_BYTES == 1024
    assert settings.MAX_AUDIO_DURATION_SECONDS == 42
    assert settings.DEVICE == "cpu"
    assert settings.STT_API_KEY.get_secret_value() == "test-secret"


def test_process_environment_overrides_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("STT_API_KEY=dotenv-secret\n", encoding="utf-8")
    monkeypatch.setenv("STT_API_KEY", "process-secret")

    settings = Settings(_env_file=env_file)

    assert settings.STT_API_KEY.get_secret_value() == "process-secret"
