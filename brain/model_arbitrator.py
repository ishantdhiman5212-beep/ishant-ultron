"""
Project Ultron OMEGA-CORTEX v7.0 - Hydra 3-Brain Dynamic Model Arbitrator
Routes queries dynamically across:
1. Groq Cloud (`qwen/qwen3.8-27b` / `openai/gpt-oss-120b`) with 2x key rotation + HTTP/2 pooling
2. Google Cloud (`gemini-3.5-flash-lite` / `gemini-3.8-flash`) with 2x key rotation + HTTP/2 + vision
3. Offline Survival Backup (`Ollama`) loaded strictly on-demand when offline with `keep_alive: "3m"`,
   `num_ctx: 4096`, `temperature: 0.1` (0 MB VRAM consumed while Cloud Brains are healthy).

Full Dual-Persona Parity: Works identically for Ultron and Ai Hoshino (Oshi no Ko).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from agent.ai_quality_enhancer import ai_quality_enhancer
from agent.emotion_engine import emotion_engine
from brain.key_pool_manager import KeySlot, key_pool_manager
from config.persona import persona
from core.config import settings
from core.state_store import state_store
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.ModelArbitrator")

_HTTP2_AVAILABLE: bool = importlib.util.find_spec("h2") is not None


@dataclass(frozen=True, slots=True)
class BrainResponse:
    """Structured response envelope from Hydra 3-Brain Arbitrator."""

    text: str
    provider: str
    model: str
    key_slot: str
    latency_ms: float
    offline_fallback: bool = False


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota"))


_OLLAMA_BOOT_LOCK = threading.Lock()


def ensure_ollama_running(host: Optional[str] = None, timeout_sec: float = 4.0) -> bool:
    """
    Verifies local Ollama daemon reachability on `:11434`. If unreachable, spawns
    `ollama serve` headless (`CREATE_NO_WINDOW`) and polls up to `timeout_sec` seconds.
    """
    base_url = (host or settings.OLLAMA_HOST).rstrip("/")

    def _is_alive() -> bool:
        try:
            req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                return resp.status == 200
        except Exception:
            return False

    if _is_alive():
        return True

    with _OLLAMA_BOOT_LOCK:
        if _is_alive():
            return True

        local_bin = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        bin_path = str(local_bin) if local_bin.exists() else (shutil.which("ollama") or "")
        if not bin_path:
            logger.warning("Ollama binary not found; cannot auto-start offline daemon.")
            return False

        env = os.environ.copy()
        env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
        env.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
        env.setdefault("OLLAMA_MAX_LOADED_MODELS", "1")
        env.setdefault("OLLAMA_NUM_PARALLEL", "1")
        env.setdefault("OLLAMA_KEEP_ALIVE", "3m")

        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS

        try:
            logger.info("Ollama daemon unreachable on %s; auto-starting headless 'ollama serve'...", base_url)
            subprocess.Popen(
                [bin_path, "serve"],
                env=env,
                creationflags=flags,
                close_fds=(sys.platform != "win32"),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            logger.warning("Failed spawning headless Ollama daemon: %s", exc)
            return False

        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        while time.monotonic() < deadline:
            if _is_alive():
                logger.info("Ollama daemon is now reachable on %s.", base_url)
                return True
            time.sleep(0.25)

        logger.warning("Ollama daemon did not become reachable within %.1fs.", timeout_sec)
        return False


class HydraModelArbitrator:
    """Hydra 3-Brain Router with persistent HTTP/2 connection pooling & Token-Diet JSON mode."""

    _instance: Optional["HydraModelArbitrator"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "HydraModelArbitrator":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self.key_pool = key_pool_manager
        self._groq_clients: Dict[str, Any] = {}
        self._gemini_clients: Dict[str, Any] = {}
        self._client_lock = threading.Lock()
        self._http_limits = httpx.Limits(
            max_keepalive_connections=10,
            max_connections=20,
            keepalive_expiry=120.0,
        )
        self._http_timeout = httpx.Timeout(2.2, connect=1.2, read=2.2, write=2.2)
        self._sync_http_client: Optional[httpx.Client] = None
        self._async_http_client: Optional[httpx.AsyncClient] = None
        self._pool_warmed: bool = False
        self._stats_lock = threading.Lock()
        self._routing_stats: Dict[str, int] = {
            "reflex_hits": 0,
            "cache_hits": 0,
            "local_calls": 0,
            "cloud_calls": 0,
        }
        self._initialized = True

    def record_routing_hit(self, tier: str) -> None:
        """Records Reflex/Cache/Local/Cloud routing counts and updates HUD summary."""
        key_map = {
            "reflex": "reflex_hits",
            "cache": "cache_hits",
            "local": "local_calls",
            "ollama": "local_calls",
            "cloud": "cloud_calls",
            "groq": "cloud_calls",
            "google": "cloud_calls",
        }
        bucket = key_map.get((tier or "").lower(), "")
        if not bucket:
            return
        with self._stats_lock:
            self._routing_stats[bucket] += 1
            s = dict(self._routing_stats)
        summary = f"HYBRID R:{s['reflex_hits']} C:{s['cache_hits']} L:{s['local_calls']} A:{s['cloud_calls']}"
        state_store.update_brain(routing_summary=summary)

    def get_routing_stats(self) -> Dict[str, int]:
        with self._stats_lock:
            return dict(self._routing_stats)

    def get_sync_http_client(self) -> httpx.Client:
        """Singleton warm HTTP/2 synchronous connection pool shared across Groq & Gemini."""
        with self._client_lock:
            if self._sync_http_client is None or self._sync_http_client.is_closed:
                self._sync_http_client = httpx.Client(
                    http2=_HTTP2_AVAILABLE,
                    timeout=self._http_timeout,
                    limits=self._http_limits,
                )
            return self._sync_http_client

    def get_async_http_client(self) -> httpx.AsyncClient:
        """Singleton warm HTTP/2 asynchronous connection pool (`httpx.AsyncClient`)."""
        with self._client_lock:
            if self._async_http_client is None or self._async_http_client.is_closed:
                self._async_http_client = httpx.AsyncClient(
                    http2=_HTTP2_AVAILABLE,
                    timeout=self._http_timeout,
                    limits=self._http_limits,
                )
            return self._async_http_client

    def prewarm_connections(self) -> bool:
        """Pre-instantiates API clients and warms TLS/HTTP2 sockets in background."""
        if self._pool_warmed:
            return True
        try:
            client = self.get_sync_http_client()
            for slot_list_name in ("groq", "google"):
                for slot in self.key_pool._pools.get(slot_list_name, []):
                    if slot_list_name == "groq":
                        self._get_groq_client(slot.api_key)
                    else:
                        self._get_gemini_client(slot.api_key)
            for endpoint in ("https://api.groq.com", "https://generativelanguage.googleapis.com"):
                try:
                    client.head(endpoint, timeout=1.5)
                except Exception:
                    pass
            self._pool_warmed = True
            return True
        except Exception as exc:
            logger.debug("HTTP/2 pool prewarm skipped: %s", exc)
            return False

    def close_http_pools(self) -> None:
        """Closes persistent HTTP/2 clients cleanly on shutdown."""
        with self._client_lock:
            if self._sync_http_client is not None and not self._sync_http_client.is_closed:
                try:
                    self._sync_http_client.close()
                except Exception:
                    pass
                self._sync_http_client = None

    def _get_groq_client(self, api_key: str) -> Any:
        http_client = self.get_sync_http_client()
        with self._client_lock:
            if api_key not in self._groq_clients:
                from groq import Groq

                self._groq_clients[api_key] = Groq(
                    api_key=api_key,
                    http_client=http_client,
                    timeout=2.2,
                    max_retries=0,
                )
            return self._groq_clients[api_key]

    def _get_gemini_client(self, api_key: str) -> Any:
        http_client = self.get_sync_http_client()
        with self._client_lock:
            if api_key not in self._gemini_clients:
                from google import genai
                from google.genai import types

                self._gemini_clients[api_key] = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(httpx_client=http_client),
                )
            return self._gemini_clients[api_key]

    def _build_system_prompt(self, system_override: Optional[str] = None) -> str:
        if system_override:
            return system_override
        is_anime = persona.is_anime_mode()
        identity = persona.get_system_identity()
        mood_hint = emotion_engine.get_prompt_injection(is_anime=is_anime)
        return (
            f"{identity}\n"
            f"{mood_hint}\n"
            "Keep spoken answers concise, natural, and free of markdown formatting."
        )

    def _call_groq(
        self,
        slot: KeySlot,
        prompt: str,
        system_prompt: str,
        json_mode: bool = False,
        max_tokens: int = 300,
        temperature: Optional[float] = None,
    ) -> str:
        client = self._get_groq_client(slot.api_key)
        candidates = []
        for m in (settings.GROQ_MODEL, "qwen/qwen3.8-27b", "openai/gpt-oss-120b"):
            if m and m not in candidates:
                candidates.append(m)
        last_exc: Optional[Exception] = None
        eff_max_tokens = max(380, min(480, int(max_tokens))) if json_mode else int(max_tokens)
        eff_temp = float(temperature) if temperature is not None else (0.1 if json_mode else 0.65)
        for model_name in candidates:
            kwargs: Dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": eff_temp,
                "max_tokens": eff_max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = client.chat.completions.create(**kwargs)
                txt = (resp.choices[0].message.content or "").strip()
                if txt:
                    return txt
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit_error(exc):
                    raise
                low_exc = str(exc).lower()
                if json_mode and "json_validate_failed" in low_exc:
                    # Retry cleanly without strict response_format gate so partial/larger JSON succeeds
                    try:
                        retry_kwargs = dict(kwargs)
                        retry_kwargs.pop("response_format", None)
                        retry_kwargs["max_tokens"] = 480
                        retry_resp = client.chat.completions.create(**retry_kwargs)
                        retry_txt = (retry_resp.choices[0].message.content or "").strip()
                        if retry_txt:
                            return retry_txt
                    except Exception as retry_exc:
                        last_exc = retry_exc
                        if _is_rate_limit_error(retry_exc):
                            raise
                        continue
                if "404" in str(exc) or "model_not_found" in low_exc:
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        return ""

    def _call_gemini(
        self,
        slot: KeySlot,
        prompt: str,
        system_prompt: str,
        image_path: Optional[Path] = None,
        image_bytes: Optional[bytes] = None,
        image_mime: str = "image/webp",
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        disable_thinking: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        from google.genai import types

        client = self._get_gemini_client(slot.api_key)
        contents: List[Any] = [prompt]
        if image_bytes:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
        elif image_path is not None and Path(image_path).exists():
            raw_bytes = Path(image_path).read_bytes()
            mime = "image/webp" if str(image_path).lower().endswith(".webp") else "image/png"
            contents.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime))

        eff_tokens = int(max_tokens) if max_tokens is not None else (300 if json_mode else 512)
        eff_temp = float(temperature) if temperature is not None else (0.1 if json_mode else 0.7)
        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": eff_temp,
            "max_output_tokens": eff_tokens,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if disable_thinking and hasattr(types, "ThinkingConfig"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        candidates = []
        for m in (settings.GEMINI_MODEL, "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash"):
            if m and m not in candidates:
                candidates.append(m)

        last_exc: Optional[Exception] = None
        for model_name in candidates:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                txt = (resp.text or "").strip()
                if txt:
                    return txt
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit_error(exc):
                    raise
                msg = str(exc)
                if "404" in msg or "503" in msg or "UNAVAILABLE" in msg or "NOT_FOUND" in msg:
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        return ""

    def _call_ollama_offline(
        self,
        prompt: str,
        system_prompt: str,
        image_path: Optional[Path] = None,
        image_bytes: Optional[bytes] = None,
        json_mode: bool = False,
    ) -> str:
        """
        On-demand fallback strictly when offline: local DDR5 Ollama models
        (`keep_alive: "3m"`, 0 MB LLM VRAM when online).
        """
        from core.hardware_governor import hardware_governor

        if not ensure_ollama_running(settings.OLLAMA_HOST, timeout_sec=4.0):
            raise RuntimeError("Local Ollama daemon is unreachable and could not be auto-started.")

        candidates = []
        for m in (settings.OLLAMA_OFFLINE_MODEL, "ultron-vision", "ultron-coder", "qwen2.5vl:3b"):
            if m and m not in candidates:
                candidates.append(m)

        for model_name in candidates:
            vram_stats = hardware_governor.get_rtx3050_vram_mb()
            free_vram_mb = float(vram_stats.get("free_mb", 0.0))
            if free_vram_mb < 1600.0:
                num_gpu = 0
                num_thread = 8
            else:
                opt = hardware_governor.get_optimal_gpu_layers(model_name)
                raw_gpu = int(opt.get("num_gpu", 0))
                num_gpu = min(10, raw_gpu) if raw_gpu > 0 else 10
                num_thread = 8

            payload: Dict[str, Any] = {
                "model": model_name,
                "prompt": f"{system_prompt}\n\nUser: {prompt}\nAssistant:",
                "stream": False,
                "keep_alive": "60s",
                "options": {
                    "use_mmap": True,
                    "num_ctx": 2048,
                    "num_gpu": num_gpu,
                    "num_thread": num_thread,
                    "temperature": 0.1,
                },
            }
            if json_mode:
                payload["format"] = "json"
            if image_bytes:
                payload["images"] = [base64.b64encode(image_bytes).decode("ascii")]
            elif image_path is not None and Path(image_path).exists():
                payload["images"] = [base64.b64encode(Path(image_path).read_bytes()).decode("ascii")]

            req = urllib.request.Request(
                f"{settings.OLLAMA_HOST}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=25.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    txt = str(data.get("response", "")).strip()
                    if txt:
                        return txt
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
        return ""

    def generate(
        self,
        prompt: str,
        *,
        image_path: Optional[Path] = None,
        image_bytes: Optional[bytes] = None,
        image_mime: str = "image/webp",
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        max_tokens: int = 300,
        prefer_provider: Optional[str] = None,
        force_offline: bool = False,
        refine_persona: bool = True,
        disable_thinking: bool = False,
        temperature: Optional[float] = None,
    ) -> BrainResponse:
        """
        Executes Hydra 3-Brain routing with persistent HTTP/2 pooling, automatic dual-key
        rotation, 60s HTTP-429 circuit breaking, and offline-only `keep_alive="3m"` Ollama backup.
        """
        sys_prompt = self._build_system_prompt(system_prompt)
        is_anime = persona.is_anime_mode()
        eff_max_tokens = (
            max(380, min(680, int(max_tokens))) if json_mode else max(int(max_tokens), 420)
        )
        has_image = (image_path is not None) or bool(image_bytes)

        # Smart local preference override when UI switched to Sovereign RAM mode cleanly
        if not force_offline and prefer_provider is None:
            try:
                from agent.model_router import model_router
                if getattr(model_router, "fast_voice_mode", "cloud") == "local":
                    force_offline = True
            except Exception:
                pass

        if force_offline:
            providers_order: List[str] = ["ollama"]
        elif has_image:
            providers_order = ["google", "ollama"]
        elif prefer_provider == "google":
            providers_order = ["google", "groq", "ollama"]
        else:
            providers_order = ["groq", "google", "ollama"]

        for provider in providers_order:
            if provider in ("groq", "google"):
                max_attempts = max(1, len(self.key_pool._pools.get(provider, [])))
                for _ in range(max_attempts):
                    slot = self.key_pool.acquire_key(provider)
                    if slot is None:
                        break
                    t0 = time.perf_counter_ns()
                    try:
                        if provider == "groq":
                            groq_kw: Dict[str, Any] = {
                                "json_mode": json_mode,
                                "max_tokens": eff_max_tokens,
                            }
                            if temperature is not None:
                                groq_kw["temperature"] = temperature
                            raw_text = self._call_groq(slot, prompt, sys_prompt, **groq_kw)
                            model_name = settings.GROQ_MODEL
                        else:
                            gem_kw: Dict[str, Any] = {
                                "image_path": image_path,
                                "json_mode": json_mode,
                            }
                            if image_bytes:
                                gem_kw["image_bytes"] = image_bytes
                                gem_kw["image_mime"] = image_mime
                            if max_tokens != 300:
                                gem_kw["max_tokens"] = eff_max_tokens
                            if disable_thinking:
                                gem_kw["disable_thinking"] = disable_thinking
                            if temperature is not None:
                                gem_kw["temperature"] = temperature
                            raw_text = self._call_gemini(slot, prompt, sys_prompt, **gem_kw)
                            model_name = settings.GEMINI_MODEL

                        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                        if raw_text:
                            self.key_pool.record_success(provider, slot.slot_id, latency_ms)
                            self.record_routing_hit(provider)
                            telemetry.record_ms(f"brain_{provider}_ms", latency_ms)
                            final_text = (
                                ai_quality_enhancer.refine_spoken_dialogue(
                                    raw_text, is_anime_mode=is_anime, prompt=prompt
                                )
                                if (refine_persona and not json_mode)
                                else raw_text
                            )
                            state_store.update_brain(
                                active_provider=provider,
                                active_model=model_name,
                                active_key_slot=slot.slot_id,
                                offline_mode=False,
                                active_persona=persona.active_persona,
                            )
                            return BrainResponse(
                                text=final_text,
                                provider=provider,
                                model=model_name,
                                key_slot=slot.slot_id,
                                latency_ms=round(latency_ms, 2),
                                offline_fallback=False,
                            )
                    except Exception as exc:
                        if _is_rate_limit_error(exc):
                            self.key_pool.record_rate_limit(provider, slot.slot_id, cooldown_sec=60.0)
                        else:
                            msg_low = str(exc).lower()
                            is_auth = any(t in msg_low for t in ("401", "403", "invalid_api_key", "api_key_invalid", "unauthorized"))
                            self.key_pool.record_error(provider, slot.slot_id, auth_error=is_auth)
                            logger.warning("%s (%s) call error: %s", provider, slot.slot_id, exc)
            else:
                t0 = time.perf_counter_ns()
                try:
                    raw_text = (
                        self._call_ollama_offline(
                            prompt, sys_prompt, image_path=image_path, image_bytes=image_bytes, json_mode=json_mode
                        )
                        if image_bytes
                        else self._call_ollama_offline(
                            prompt, sys_prompt, image_path=image_path, json_mode=json_mode
                        )
                    )
                    latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                    if raw_text:
                        self.record_routing_hit("local")
                        telemetry.record_ms("brain_ollama_ms", latency_ms)
                        final_text = (
                            ai_quality_enhancer.refine_spoken_dialogue(
                                raw_text, is_anime_mode=is_anime, prompt=prompt
                            )
                            if (refine_persona and not json_mode)
                            else raw_text
                        )
                        state_store.update_brain(
                            active_provider="ollama",
                            active_model=settings.OLLAMA_OFFLINE_MODEL,
                            active_key_slot="local_qwen3b",
                            offline_mode=True,
                            active_persona=persona.active_persona,
                        )
                        return BrainResponse(
                            text=final_text,
                            provider="ollama",
                            model=settings.OLLAMA_OFFLINE_MODEL,
                            key_slot="local_qwen3b",
                            latency_ms=round(latency_ms, 2),
                            offline_fallback=True,
                        )
                except Exception as exc:
                    logger.warning("Offline Ollama fallback error: %s", exc)

        fallback_msg = (
            "I'm having trouble reaching cloud or local neural brains right now, Ishu, but OS reflex controls remain online."
            if not is_anime
            else "I can't reach the cloud or local neural brains right now, Ishu, though I can still run all your desktop controls."
        )
        return BrainResponse(
            text=fallback_msg,
            provider="degraded",
            model="none",
            key_slot="none",
            latency_ms=0.0,
            offline_fallback=True,
        )

    def _hedged_groq_stream(
        self,
        slots: List[Any],
        prompt: str,
        sys_prompt: str,
        *,
        json_mode: bool,
        max_tokens: int,
        task_profile: str,
        cancel_event: Optional[threading.Event],
    ):
        """
        SERAPHIM-APEX v30.0: Speculative Stream Hedging across top-2 Groq key slots.
        If slot #1 has 0 SSE bytes past `max(220ms, 1.75 * ema_ttft_ms)`, launches slot #2
        in parallel, accepts the first token winner, and immediately cancels the slower socket.
        """
        import queue

        primary = slots[0]
        hedge_wait_s = max(0.220, 1.75 * float(getattr(primary, "ema_ttft_ms", 180.0)) / 1000.0)
        q: queue.Queue[Tuple[str, Any]] = queue.Queue()
        first_evt = threading.Event()
        winner_lock = threading.Lock()
        winner: Dict[str, Optional[str]] = {"slot_id": None}
        c_flags = {s.slot_id: threading.Event() for s in slots[:2]}
        t_global = time.perf_counter_ns()

        def _worker(slot_obj: Any) -> None:
            sid = slot_obj.slot_id
            local_t0 = time.perf_counter_ns()
            ttft_recorded = False
            try:
                client = self._get_groq_client(slot_obj.api_key)
                kwargs: Dict[str, Any] = {
                    "model": settings.GROQ_MODEL or "qwen/qwen3.8-27b",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1 if json_mode else 0.6,
                    "max_tokens": max(380, int(max_tokens)) if json_mode else int(max_tokens),
                    "stream": True,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                stream = client.chat.completions.create(**kwargs)
                try:
                    for chunk in stream:
                        if c_flags[sid].is_set() or (cancel_event is not None and cancel_event.is_set()):
                            return
                        delta = ""
                        if getattr(chunk, "choices", None):
                            delta = getattr(chunk.choices[0].delta, "content", "") or ""
                        if not delta:
                            continue
                        with winner_lock:
                            if winner["slot_id"] is None:
                                winner["slot_id"] = sid
                                first_evt.set()
                                for other_sid, evt in c_flags.items():
                                    if other_sid != sid:
                                        evt.set()
                            elif winner["slot_id"] != sid:
                                return
                        if not ttft_recorded:
                            ttft_recorded = True
                            ttft_ms = (time.perf_counter_ns() - local_t0) / 1_000_000.0
                            self.key_pool.record_ttft("groq", sid, ttft_ms, task_profile=task_profile)
                        q.put(("delta", delta))
                finally:
                    close_fn = getattr(stream, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                with winner_lock:
                    if winner["slot_id"] == sid:
                        lat_ms = (time.perf_counter_ns() - t_global) / 1_000_000.0
                        self.key_pool.record_success("groq", sid, lat_ms, task_profile=task_profile)
                        self.record_routing_hit("groq")
                        state_store.update_brain(active_provider="groq", active_key_slot=sid, offline_mode=False)
                        q.put(("done", sid))
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    self.key_pool.record_rate_limit("groq", sid, cooldown_sec=60.0)
                else:
                    self.key_pool.record_error("groq", sid)
                q.put(("err", sid))

        t1 = threading.Thread(target=_worker, args=(primary,), name="UltronHedgePrimary", daemon=True)
        t1.start()

        t2: Optional[threading.Thread] = None
        if len(slots) > 1:
            got_fast = first_evt.wait(timeout=hedge_wait_s)
            if not got_fast and (cancel_event is None or not cancel_event.is_set()):
                t2 = threading.Thread(target=_worker, args=(slots[1],), name="UltronHedgeBackup", daemon=True)
                t2.start()

        err_count = 0
        expected = 2 if t2 is not None else 1
        while True:
            if cancel_event is not None and cancel_event.is_set():
                for evt in c_flags.values():
                    evt.set()
                return
            try:
                kind, val = q.get(timeout=0.05)
            except queue.Empty:
                if not t1.is_alive() and (t2 is None or not t2.is_alive()):
                    break
                continue
            if kind == "delta":
                yield str(val)
            elif kind == "done":
                break
            elif kind == "err":
                err_count += 1
                with winner_lock:
                    if winner["slot_id"] is None and len(slots) > 1 and t2 is None and err_count == 1:
                        t2 = threading.Thread(target=_worker, args=(slots[1],), name="UltronHedgeFailover", daemon=True)
                        t2.start()
                        expected = 2
                        continue
                if err_count >= expected and winner["slot_id"] is None:
                    break

    def stream_generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        max_tokens: int = 360,
        cancel_event: Optional[threading.Event] = None,
        task_profile: str = "FAST_DAG",
        hedge: bool = True,
    ):
        """
        Yields raw SSE token deltas from Groq (`stream=True` with optional speculative hedging),
        Gemini (`generate_content_stream`), or Ollama (`/api/generate stream=True`),
        aborting immediately when `cancel_event` trips.
        """
        sys_prompt = self._build_system_prompt(system_prompt)
        yielded_any = False

        # Tier 1: Groq SSE Stream (with Contextual Bandit + Speculative Hedging when >=2 slots healthy)
        if hedge:
            pair = self.key_pool.acquire_top_pair("groq", task_profile=task_profile)
            if len(pair) >= 2:
                for delta in self._hedged_groq_stream(
                    pair,
                    prompt,
                    sys_prompt,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                    task_profile=task_profile,
                    cancel_event=cancel_event,
                ):
                    yielded_any = True
                    yield delta
                if yielded_any:
                    return

        for _attempt in range(max(1, len(self.key_pool._pools.get("groq", [])) or 1)):
            if cancel_event is not None and cancel_event.is_set():
                return
            slot = self.key_pool.acquire_key("groq", task_profile=task_profile)
            if slot is None:
                break
            try:
                client = self._get_groq_client(slot.api_key)
                kwargs: Dict[str, Any] = {
                    "model": settings.GROQ_MODEL or "qwen/qwen3.8-27b",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1 if json_mode else 0.6,
                    "max_tokens": max(380, int(max_tokens)) if json_mode else int(max_tokens),
                    "stream": True,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                t0 = time.perf_counter_ns()
                ttft_done = False
                stream = client.chat.completions.create(**kwargs)
                try:
                    for chunk in stream:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        delta = ""
                        if getattr(chunk, "choices", None):
                            delta = getattr(chunk.choices[0].delta, "content", "") or ""
                        if delta:
                            if not ttft_done:
                                ttft_done = True
                                self.key_pool.record_ttft(
                                    "groq",
                                    slot.slot_id,
                                    (time.perf_counter_ns() - t0) / 1_000_000.0,
                                    task_profile=task_profile,
                                )
                            yielded_any = True
                            yield delta
                finally:
                    close_fn = getattr(stream, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                if yielded_any:
                    lat_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                    self.key_pool.record_success("groq", slot.slot_id, lat_ms, task_profile=task_profile)
                    self.record_routing_hit("groq")
                    state_store.update_brain(active_provider="groq", active_key_slot=slot.slot_id, offline_mode=False)
                    return
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    self.key_pool.record_rate_limit("groq", slot.slot_id, cooldown_sec=60.0)
                else:
                    self.key_pool.record_error("groq", slot.slot_id)
                if yielded_any:
                    return

        # Tier 2: Google Gemini Stream
        for _attempt in range(max(1, len(self.key_pool._pools.get("google", [])) or 1)):
            if cancel_event is not None and cancel_event.is_set():
                return
            slot = self.key_pool.acquire_key("google", task_profile=task_profile)
            if slot is None:
                break
            try:
                from google.genai import types

                client = self._get_gemini_client(slot.api_key)
                cfg = types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    temperature=0.1 if json_mode else 0.65,
                    max_output_tokens=420 if json_mode else int(max_tokens),
                    response_mime_type="application/json" if json_mode else "text/plain",
                )
                t0 = time.perf_counter_ns()
                for chunk in client.models.generate_content_stream(
                    model=settings.GEMINI_MODEL or "gemini-3.5-flash-lite",
                    contents=[prompt],
                    config=cfg,
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    txt = getattr(chunk, "text", "") or ""
                    if txt:
                        yielded_any = True
                        yield txt
                if yielded_any:
                    lat_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                    self.key_pool.record_success("google", slot.slot_id, lat_ms)
                    self.record_routing_hit("google")
                    state_store.update_brain(active_provider="google", active_key_slot=slot.slot_id, offline_mode=False)
                    return
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    self.key_pool.record_rate_limit("google", slot.slot_id, cooldown_sec=60.0)
                else:
                    self.key_pool.record_error("google", slot.slot_id)
                if yielded_any:
                    return

        # Tier 3: Ollama Local Stream Fallback
        if cancel_event is not None and cancel_event.is_set():
            return
        try:
            if ensure_ollama_running(settings.OLLAMA_HOST, timeout_sec=3.0):
                payload = {
                    "model": settings.OLLAMA_OFFLINE_MODEL or "qwen2.5vl:3b",
                    "prompt": f"{sys_prompt}\n\nUser: {prompt}\nAssistant:",
                    "stream": True,
                    "keep_alive": "60s",
                    "options": {"use_mmap": True, "num_ctx": 2048, "num_gpu": 0, "num_thread": 8, "temperature": 0.1},
                }
                if json_mode:
                    payload["format"] = "json"
                req = urllib.request.Request(
                    f"{settings.OLLAMA_HOST}/api/generate",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    for raw_line in resp:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        tok = str(obj.get("response", "") or "")
                        if tok:
                            yielded_any = True
                            yield tok
                if yielded_any:
                    self.record_routing_hit("local")
                    state_store.update_brain(active_provider="ollama", active_key_slot="local_qwen3b", offline_mode=True)
        except Exception as exc:
            logger.debug("Ollama stream fallback skipped: %s", exc)


model_arbitrator = HydraModelArbitrator()
