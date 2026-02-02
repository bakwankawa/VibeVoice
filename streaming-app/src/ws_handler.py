"""WebSocket session: LLM stream -> clean text (stream to client); sentence-sized chunks -> TTS worker -> audio. Simultaneous streaming."""
import asyncio
import base64
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import WebSocket

from . import config
from .llm import stream_completion
from .text_cleaner import clean_for_display_and_tts
from . import tts as tts_module

SAMPLE_RATE = 24_000
# Minimum phrase length before sending to TTS (avoid tiny fragments).
MIN_PHRASE_CHARS = 20
# If no sentence end after this many chars, flush a chunk so TTS can start.
MAX_BUFFER_CHARS = 100

logger = logging.getLogger(__name__)


def _log_event(event: str, **data: Any) -> None:
    logger.info(
        json.dumps({"event": event, **data}, default=str),
        extra={"event": event, **data},
    )


def _tts_worker(
    tts_queue: queue.Queue,
    voices_dir: Path,
    queue_put: Callable[[Any], None],
    loop: asyncio.AbstractEventLoop,
    t0_ref: list,
    stop_event: threading.Event,
) -> None:
    """Consume phrases from tts_queue; run TTS for each; push ('audio', b64) to queue_put. Stops only on None (so we never cut off queued audio)."""
    speech_first_logged = False
    while True:
        try:
            phrase = tts_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        except Exception:
            break
        if phrase is None:
            break
        phrase = phrase.strip()
        if not phrase or len(phrase) < MIN_PHRASE_CHARS:
            continue
        try:
            for chunk in tts_module.stream_audio(phrase, voices_dir, stop_event=stop_event):
                arr = chunk.astype("float32")
                b64 = base64.b64encode(arr.tobytes()).decode("ascii")
                if t0_ref and not speech_first_logged:
                    speech_first_logged = True
                    ms = round((time.perf_counter() - t0_ref[0]) * 1000, 2)
                    _log_event("speech_first_ms", ms=ms)
                loop.call_soon_threadsafe(queue_put, ("audio", b64))
        except Exception as e:
            logger.warning("TTS chunk failed for phrase %s: %s", phrase[:50], e)
    loop.call_soon_threadsafe(queue_put, ("done", None))


def _run_producer(
    user_content: str,
    queue_put: Callable[[Any], None],
    voices_dir: Path,
    loop: asyncio.AbstractEventLoop,
    stop_event: threading.Event,
    stop_reason: list,
) -> None:
    """Stream LLM text in real time; on sentence/chunk boundary push phrase to TTS worker. Stops when stop_event is set."""
    t0 = time.perf_counter()
    t0_ref: list = [t0]
    tts_queue: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=_tts_worker,
        args=(tts_queue, voices_dir, queue_put, loop, t0_ref, stop_event),
        daemon=True,
    )
    worker.start()

    def flush_phrase(phrase: str) -> None:
        if not phrase or len(phrase.strip()) < MIN_PHRASE_CHARS:
            return
        tts_queue.put(phrase.strip())

    try:
        buffer: list[str] = []
        llm_first_ms: Optional[float] = None
        for delta in stream_completion(user_content):
            if stop_event.is_set():
                reason = stop_reason[0] if stop_reason else None
                _log_event("producer_stopped_early", reason=reason, ms=round((time.perf_counter() - t0) * 1000, 2))
                break
            cleaned = clean_for_display_and_tts(delta or "")
            if not cleaned:
                continue
            if llm_first_ms is None:
                llm_first_ms = (time.perf_counter() - t0) * 1000
                _log_event("llm_first_token_ms", ms=round(llm_first_ms, 2))
            loop.call_soon_threadsafe(queue_put, ("text", cleaned))
            buffer.append(cleaned)
            combined = "".join(buffer)
            # Sentence end: flush phrase if long enough
            pos = max(combined.rfind("."), combined.rfind("!"), combined.rfind("?"))
            if pos != -1:
                phrase = combined[: pos + 1].strip()
                if len(phrase) >= MIN_PHRASE_CHARS:
                    flush_phrase(phrase)
                    buffer.clear()
                    if pos + 1 < len(combined):
                        buffer.append(combined[pos + 1 :])
                    combined = "".join(buffer)
            # No sentence end but buffer large: flush chunk so TTS can start
            if len(combined) >= MAX_BUFFER_CHARS:
                chunk = combined[:MAX_BUFFER_CHARS]
                last_space = chunk.rfind(" ")
                if last_space >= MIN_PHRASE_CHARS:
                    chunk = chunk[: last_space + 1]
                if len(chunk.strip()) >= MIN_PHRASE_CHARS:
                    flush_phrase(chunk)
                    rest = combined[len(chunk) :]
                    buffer.clear()
                    if rest:
                        buffer.append(rest)

        remainder = "".join(buffer).strip()
        if remainder:
            flush_phrase(remainder)
        llm_complete_ms = round((time.perf_counter() - t0) * 1000, 2)
        _log_event("llm_complete_ms", ms=llm_complete_ms)
        tts_queue.put(None)
        worker.join(timeout=120.0)
        speech_complete_ms = round((time.perf_counter() - t0) * 1000, 2)
        _log_event("speech_complete_ms", ms=speech_complete_ms)
    except Exception as e:
        logger.exception("producer error")
        tts_queue.put(None)
        worker.join(timeout=5.0)
        loop.call_soon_threadsafe(queue_put, ("error", str(e)))


async def handle_websocket(
    ws: WebSocket,
    voices_dir: Path,
) -> None:
    """Accept one message (type=message, content=user text); stream text + audio; send done or error."""
    await ws.accept()
    try:
        raw = await ws.receive_text()
    except Exception as e:
        await ws.send_json({"type": "error", "message": str(e)})
        await ws.close()
        return
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError:
        await ws.send_json({"type": "error", "message": "Invalid JSON"})
        await ws.close()
        return
    if msg.get("type") != "message":
        await ws.send_json({"type": "error", "message": "Expected type=message"})
        await ws.close()
        return
    user_content = (msg.get("content") or "").strip()
    if not user_content:
        await ws.send_json({"type": "error", "message": "Empty content"})
        await ws.close()
        return

    _log_event("request_start", content_length=len(user_content))
    stop_event = threading.Event()
    stop_reason: list = [None]  # "client" | "cleanup" | None; set by listen_for_stop or finally
    out_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def put(item: Any) -> None:
        out_queue.put_nowait(item)

    thread = threading.Thread(
        target=_run_producer,
        args=(user_content, put, voices_dir, loop, stop_event, stop_reason),
        daemon=True,
    )
    thread.start()

    async def listen_for_stop() -> None:
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict) and data.get("type") == "stop" and "content" not in data:
                        stop_reason[0] = "client"
                        stop_event.set()
                        break
                except (json.JSONDecodeError, TypeError):
                    pass
        except Exception:
            pass

    stop_task = asyncio.create_task(listen_for_stop())
    error_exit = False
    try:
        while True:
            try:
                item = await asyncio.wait_for(out_queue.get(), timeout=300.0)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "error", "message": "Timeout"})
                error_exit = True
                break
            kind, payload = item[0], item[1]
            if kind == "text":
                await ws.send_json({"type": "text", "content": payload})
            elif kind == "audio":
                await ws.send_json({"type": "audio", "data": payload, "sample_rate": SAMPLE_RATE})
            elif kind == "done":
                await ws.send_json({"type": "done"})
                break
            elif kind == "error":
                await ws.send_json({"type": "error", "message": payload or "Unknown error"})
                error_exit = True
                break
    except Exception as e:
        logger.exception("ws send error")
        error_exit = True
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        if error_exit:
            stop_reason[0] = "cleanup"
            stop_event.set()
        stop_task.cancel()
        try:
            await stop_task
        except asyncio.CancelledError:
            pass
        thread.join(timeout=5.0)
