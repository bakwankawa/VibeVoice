"""Env-only config. No secrets in code; all values from os.environ."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from streaming-app dir so local uvicorn run sees vars (Docker uses env_file)
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)


def _str(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except (TypeError, ValueError):
        return default


def _bool(key: str, default: bool = False) -> bool:
    v = os.environ.get(key, "").strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return default


# Azure OpenAI (set in .env)
azure_endpoint = _str("AZURE_OPENAI_ENDPOINT")
azure_api_key = _str("AZURE_OPENAI_API_KEY")
azure_deployment = _str("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2-chat")
azure_api_version = _str("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
# Warm first request: one minimal streaming call at startup so first user request reuses connection (reduces cold TTFT).
llm_warmup = _bool("LLM_WARMUP", True)

# VibeVoice TTS
model_path = _str("MODEL_PATH", "microsoft/VibeVoice-Realtime-0.5B")
model_device = _str("MODEL_DEVICE", "cuda")
voice_preset = _str("VOICE_PRESET", "in-Samuel_man")
# VOICES_DIR: path to demo/voices/streaming_model; empty = use repo-relative default in tts.py
voices_dir = _str("VOICES_DIR")

# App
app_port = _int("APP_PORT", 5000)
log_level = _str("LOG_LEVEL", "INFO")

# Resolve voices dir: if VOICES_DIR set, use it; else default relative to repo root (set at runtime)
def get_voices_dir(repo_root: Path) -> Path:
    if voices_dir:
        return Path(voices_dir)
    return repo_root / "demo" / "voices" / "streaming_model"
