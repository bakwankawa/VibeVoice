"""FastAPI app: static mount, WebSocket /ws, startup init (Azure client + TTS)."""
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from . import config
from . import llm
from . import tts
from .ws_handler import handle_websocket

logging.basicConfig(
    level=getattr(logging, config.log_level.upper(), logging.INFO),
    format="%(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Streaming LLM + TTS (Bahasa Indonesia)")

# Repo root: src/main.py -> streaming-app -> repo
_STREAMING_APP_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _STREAMING_APP_DIR.parent
_STATIC_DIR = _STREAMING_APP_DIR / "static"
_VOICES_DIR = config.get_voices_dir(_REPO_ROOT)


@app.on_event("startup")
async def startup() -> None:
    if config.azure_endpoint and config.azure_api_key:
        llm.get_client()
        logger.info("Azure OpenAI client initialized")
        if getattr(config, "llm_warmup", True):
            try:
                for _ in llm.stream_completion("."):
                    break
                logger.info("LLM connection warmed (first user request will reuse)")
            except Exception as e:
                logger.warning("LLM warmup skipped: %s", e)
    if _VOICES_DIR.exists():
        tts.get_tts_service(_VOICES_DIR)
        logger.info("TTS service initialized (voice: %s)", config.voice_preset)
    app.state.voices_dir = _VOICES_DIR


@app.websocket("/ws")
async def websocket_route(ws: WebSocket) -> None:
    await handle_websocket(ws, app.state.voices_dir)


if _STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
else:
    @app.get("/")
    async def root():
        return {"message": "Static files not found; mount static/."}
