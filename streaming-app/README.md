# Streaming LLM + TTS (Bahasa Indonesia)

Input text from the browser; get streamed GPT response in Bahasa Indonesia plus Indonesian TTS audio. Backend uses WebSockets for bi-directional streaming.

## Prerequisites

- Docker and Docker Compose
- For local run: Python 3.11+, and this repo installed (`pip install -e .`)

## Run with Docker

1. Copy env and fill in secrets (no secrets in code):

   ```bash
   cp streaming-app/.env.example streaming-app/.env
   # Edit streaming-app/.env: set AZURE_OPENAI_API_KEY, etc.
   ```

2. From **repo root**:

   ```bash
   docker compose -f streaming-app/docker-compose.yml up --build
   ```

3. Open http://localhost:5000 (or the port set by `APP_PORT` in `.env`).

## Local run (development)

From repo root:

1. Install repo and app deps:

   ```bash
   pip install -e .
   pip install -r streaming-app/requirements.txt
   ```

2. Set env (e.g. copy `.env.example` to `.env` and fill). Ensure `VOICES_DIR` points to `demo/voices/streaming_model` if not using default, or leave empty to use repo-relative path.

3. Run:

   ```bash
   cd streaming-app && PYTHONPATH=.. uvicorn src.main:app --host 0.0.0.0 --port 5000
   ```

4. Open http://localhost:5000.
