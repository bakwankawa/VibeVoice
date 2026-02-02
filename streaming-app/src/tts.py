"""VibeVoice TTS adapter (singleton). Mimics demo/web/app.py logic; default voice in-Samuel_man (Indonesian)."""
import copy
import os
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import torch

from vibevoice.modular.modeling_vibevoice_streaming_inference import (
    VibeVoiceStreamingForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_streaming_processor import (
    VibeVoiceStreamingProcessor,
)
from vibevoice.modular.streamer import AudioStreamer

from . import config

SAMPLE_RATE = 24_000

_service: Optional["StreamingTTSService"] = None


class StreamingTTSService:
    """Same logic as demo/web/app.StreamingTTSService; voices_dir from config."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        inference_steps: int = 5,
        voices_dir: Optional[Path] = None,
        default_voice_key: str = "in-Samuel_man",
    ) -> None:
        self.model_path = model_path
        self.inference_steps = inference_steps
        self.sample_rate = SAMPLE_RATE
        self.voices_dir = voices_dir
        self.default_voice_key_override = default_voice_key

        self.processor: Optional[VibeVoiceStreamingProcessor] = None
        self.model: Optional[VibeVoiceStreamingForConditionalGenerationInference] = None
        self.voice_presets: Dict[str, Path] = {}
        self.default_voice_key: Optional[str] = None
        self._voice_cache: Dict[str, Tuple[object, Path, str]] = {}

        if device == "mpx":
            device = "mps"
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"
        self.device = device
        self._torch_device = torch.device(device)

    def load(self) -> None:
        if not self.voices_dir or not self.voices_dir.exists():
            raise RuntimeError(f"Voices directory not found: {self.voices_dir}")
        print(f"[startup] Loading processor from {self.model_path}")
        self.processor = VibeVoiceStreamingProcessor.from_pretrained(self.model_path)

        if self.device == "mps":
            load_dtype = torch.float32
            device_map = None
            attn_impl_primary = "sdpa"
        elif self.device == "cuda":
            load_dtype = torch.bfloat16
            device_map = "cuda"
            attn_impl_primary = "flash_attention_2"
        else:
            load_dtype = torch.float32
            device_map = "cpu"
            attn_impl_primary = "sdpa"
        print(f"Using device: {device_map}, torch_dtype: {load_dtype}, attn_implementation: {attn_impl_primary}")
        try:
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                self.model_path,
                torch_dtype=load_dtype,
                device_map=device_map,
                attn_implementation=attn_impl_primary,
            )
            if self.device == "mps":
                self.model.to("mps")
        except Exception:
            if attn_impl_primary == "flash_attention_2":
                print("Error loading the model. Trying to use SDPA.")
                self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    self.model_path,
                    torch_dtype=load_dtype,
                    device_map=self.device,
                    attn_implementation="sdpa",
                )
            else:
                raise
        self.model.eval()
        self.model.model.noise_scheduler = self.model.model.noise_scheduler.from_config(
            self.model.model.noise_scheduler.config,
            algorithm_type="sde-dpmsolver++",
            beta_schedule="squaredcos_cap_v2",
        )
        self.model.set_ddpm_inference_steps(num_steps=self.inference_steps)

        self.voice_presets = self._load_voice_presets()
        self.default_voice_key = self._determine_voice_key(self.default_voice_key_override)
        self._ensure_voice_cached(self.default_voice_key)
        print(f"[startup] Found {len(self.voice_presets)} voice presets")

    def _load_voice_presets(self) -> Dict[str, Path]:
        voices_dir = self.voices_dir
        if not voices_dir or not voices_dir.exists():
            raise RuntimeError(f"Voices directory not found: {voices_dir}")
        presets: Dict[str, Path] = {}
        for pt_path in voices_dir.rglob("*.pt"):
            presets[pt_path.stem] = pt_path
        if not presets:
            raise RuntimeError(f"No voice preset (.pt) files found in {voices_dir}")
        return dict(sorted(presets.items()))

    def _determine_voice_key(self, name: Optional[str]) -> str:
        if name and name in self.voice_presets:
            return name
        if self.default_voice_key_override in self.voice_presets:
            return self.default_voice_key_override
        return next(iter(self.voice_presets))

    def _ensure_voice_cached(self, key: str) -> Tuple[object, Path, str]:
        if key not in self.voice_presets:
            raise RuntimeError(f"Voice preset {key!r} not found")
        if key not in self._voice_cache:
            preset_path = self.voice_presets[key]
            print(f"[startup] Loading voice preset {key} from {preset_path}")
            prefilled_outputs = torch.load(
                preset_path,
                map_location=self._torch_device,
                weights_only=False,
            )
            self._voice_cache[key] = prefilled_outputs
        return self._voice_cache[key]

    def _get_voice_resources(self, requested_key: Optional[str]) -> Tuple[str, object, Path, str]:
        key = requested_key if requested_key and requested_key in self.voice_presets else self.default_voice_key
        if key is None:
            key = next(iter(self.voice_presets))
        prefilled_outputs = self._ensure_voice_cached(key)
        return key, prefilled_outputs

    def _prepare_inputs(self, text: str, prefilled_outputs: object) -> Dict[str, Any]:
        """Same as demo: process_input_with_cached_prompt only, no extra padding."""
        if not self.processor or not self.model:
            raise RuntimeError("StreamingTTSService not initialized")
        processed = self.processor.process_input_with_cached_prompt(
            text=text.strip(),
            cached_prompt=prefilled_outputs,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        return {
            k: v.to(self._torch_device) if hasattr(v, "to") else v
            for k, v in processed.items()
        }

    def _run_generation(
        self,
        inputs: Dict[str, Any],
        audio_streamer: AudioStreamer,
        errors: list,
        cfg_scale: float,
        do_sample: bool,
        temperature: float,
        top_p: float,
        refresh_negative: bool,
        prefilled_outputs: object,
        stop_event: threading.Event,
    ) -> None:
        """Same kwargs as demo/web/app._run_generation."""
        try:
            self.model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg_scale,
                tokenizer=self.processor.tokenizer,
                generation_config={
                    "do_sample": do_sample,
                    "temperature": temperature if do_sample else 1.0,
                    "top_p": top_p if do_sample else 1.0,
                },
                audio_streamer=audio_streamer,
                stop_check_fn=stop_event.is_set,
                verbose=False,
                refresh_negative=refresh_negative,
                all_prefilled_outputs=copy.deepcopy(prefilled_outputs),
            )
        except Exception as exc:
            errors.append(exc)
            traceback.print_exc()
            audio_streamer.end()

    def stream(
        self,
        text: str,
        cfg_scale: float = 1.5,
        do_sample: bool = False,
        temperature: float = 0.9,
        top_p: float = 0.9,
        refresh_negative: bool = True,
        voice_key: Optional[str] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[np.ndarray]:
        """Same flow as demo: _prepare_inputs -> _run_generation -> get_stream(0)."""
        if not text.strip():
            return
        text = text.replace("\u2019", "'")
        _, prefilled_outputs = self._get_voice_resources(voice_key)
        inputs = self._prepare_inputs(text, prefilled_outputs)
        audio_streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
        errors: list = []
        # Internal event: set when we finish consuming so generation thread can stop.
        # Do not set the external stop_event here; that is only for "user clicked Stop" in ws_handler.
        internal_done = threading.Event()

        class StopCheck:
            """Thin wrapper so generation thread stops on external stop or internal_done."""

            def is_set(self) -> bool:
                return (stop_event is not None and stop_event.is_set()) or internal_done.is_set()

        thread = threading.Thread(
            target=self._run_generation,
            kwargs={
                "inputs": inputs,
                "audio_streamer": audio_streamer,
                "errors": errors,
                "cfg_scale": cfg_scale,
                "do_sample": do_sample,
                "temperature": temperature,
                "top_p": top_p,
                "refresh_negative": refresh_negative,
                "prefilled_outputs": prefilled_outputs,
                "stop_event": StopCheck(),
            },
            daemon=True,
        )
        thread.start()
        try:
            for audio_chunk in audio_streamer.get_stream(0):
                if torch.is_tensor(audio_chunk):
                    audio_chunk = audio_chunk.detach().cpu().to(torch.float32).numpy()
                else:
                    audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
                if audio_chunk.ndim > 1:
                    audio_chunk = audio_chunk.reshape(-1)
                peak = np.max(np.abs(audio_chunk)) if audio_chunk.size else 0.0
                if peak > 1.0:
                    audio_chunk = audio_chunk / peak
                yield audio_chunk.astype(np.float32, copy=False)
        finally:
            internal_done.set()
            audio_streamer.end()
            thread.join()
            if errors:
                raise errors[0]


def get_tts_service(voices_dir: Path) -> StreamingTTSService:
    global _service
    if _service is None:
        _service = StreamingTTSService(
            model_path=config.model_path,
            device=config.model_device,
            inference_steps=5,
            voices_dir=voices_dir,
            default_voice_key=config.voice_preset or "in-Samuel_man",
        )
        _service.load()
    return _service


def stream_audio(
    text: str,
    voices_dir: Path,
    voice_key: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
) -> Iterator[np.ndarray]:
    """Yield float32 audio chunks for the given text. Uses singleton TTS service. stop_event stops generation when set."""
    service = get_tts_service(voices_dir)
    yield from service.stream(text, voice_key=voice_key or config.voice_preset, stop_event=stop_event)
