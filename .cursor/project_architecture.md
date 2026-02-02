# Project Architecture

## Overview

VibeVoice is a family of open-source voice AI models (TTS and ASR). This document describes the repository structure and the **streaming LLM + TTS demo** added under `streaming-app/`: a FastAPI + WebSocket application that streams Azure OpenAI text in Bahasa Indonesia and VibeVoice-Streaming TTS audio in real time.

## Components / Modules

| Path | Role |
|------|------|
| `vibevoice/` | Core TTS/ASR library; `modular/modeling_vibevoice_streaming_inference.py` provides streaming inference. |
| `demo/` | Standalone demos (Gradio, Colab, etc.). |
| `streaming-app/` | **Streaming LLM + TTS demo**: FastAPI backend, WebSocket handler, LLM (Azure OpenAI) and TTS (VibeVoice) adapters, static HTML frontend. |
| `streaming-app/src/main.py` | FastAPI app; WebSocket route delegates to `ws_handler.handle_websocket`. |
| `streaming-app/src/ws_handler.py` | WebSocket session: producer thread (LLM stream → phrase queue), TTS worker thread (phrase queue → TTS → audio queue), async send loop. |
| `streaming-app/src/llm.py` | Azure OpenAI streaming client (singleton); yields text deltas. |
| `streaming-app/src/tts.py` | VibeVoice TTS adapter (singleton); `stream_audio()` yields float32 chunks; respects external `stop_event` for user Stop. |
| `streaming-app/src/text_cleaner.py` | Cleans LLM output for display and TTS. |
| `streaming-app/static/index.html` | Frontend: message input, text stream, audio playback (speed control, Stop button). |
| `vllm_plugin/` | vLLM integration (e.g. ASR); `scripts/start_server.py` example port updated to 5000. |

**Bug fix (this change set):** `vibevoice/modular/modeling_vibevoice_streaming_inference.py` — `MockCacheLayer.get_mask_sizes()` now returns total KV length (cache + current chunk) so attention mask size matches tensor dimensions in streaming inference.

## Data Flow / APIs

**Streaming-app WebSocket**
1. Client sends one JSON message: `{"type": "message", "content": "user text"}`.
2. Server starts producer thread (LLM stream) and TTS worker thread. Producer pushes sentence-sized phrases to TTS queue; TTS worker runs VibeVoice and pushes base64 audio to main queue.
3. Server sends: `{"type": "text", "content": "..."}`, `{"type": "audio", "data": "<base64>", "sample_rate": 24000}`, then `{"type": "done"}` or `{"type": "error", "message": "..."}`.
4. Client may send `{"type": "stop"}` (no `content`) to stop LLM and TTS; server sets `stop_event`, producer and TTS stop gracefully.

**Config**
- `streaming-app/.env`: Azure OpenAI endpoint, API key, deployment; optional `VOICES_DIR`, `APP_PORT`.

## Deprecated / Removed

(Empty.)
