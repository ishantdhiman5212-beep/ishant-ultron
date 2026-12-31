"""
Project Ultron OMEGA-SPEC v5.0 - Unified Hardware & API Configuration
Single source of truth for ASUS TUF Gaming A15 (Ryzen 7 7435HS + RTX 3050 4GB GDDR6),
Hydra 3-Brain dual-key pools (2x Groq + 2x Google Gemini 2.5 Flash + Ollama Qwen 2.5 3B),
audio/vision pipeline budgets, and storage quotas.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class UltronSettings(BaseSettings):
    """Strongly typed system configuration for Ultron OMEGA-SPEC v5.0."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # =========================================================================
    # HYDRA 3-BRAIN CLOUD & LOCAL API KEYS
    # =========================================================================
    GROQ_API_KEY_1: str = Field(
        default="",
        description="Primary Groq Cloud API key for ultra-fast Llama-3.3-70b inference",
    )
    GROQ_API_KEY_2: str = Field(
        default="",
        description="Secondary Groq Cloud API key for token-bucket rotation & failover",
    )
    GROQ_API_KEY_3: str = Field(
        default="",
        description="Tertiary Groq Cloud API key for 3x rate-limit headroom",
    )
    GOOGLE_API_KEY_1: str = Field(
        default="",
        description="Primary Google Gemini 2.5 Flash API key",
    )
    GOOGLE_API_KEY_2: str = Field(
        default="",
        description="Secondary Google Gemini 2.5 Flash API key",
    )
    GOOGLE_API_KEY_3: str = Field(
        default="",
        description="Tertiary Google Gemini API key",
    )
    GEMINI_API_KEY: str = Field(
        default="",
        description="Legacy/Primary Gemini API key alias synchronized with GOOGLE_API_KEY_1",
    )

    GROQ_MODEL: str = Field(default="qwen/qwen3.8-27b", description="Fast Groq live LLM model")
    GEMINI_MODEL: str = Field(default="gemini-3.5-flash-lite", description="Primary Google Gemini live Flash model")
    OLLAMA_HOST: str = Field(default="http://127.0.0.1:11434", description="Local Ollama daemon REST endpoint")
    OLLAMA_OFFLINE_MODEL: str = Field(
        default="ultron-vision",
        description="On-demand offline survival backup LLM in 16GB DDR5 RAM (Zero-Idle-VRAM policy)",
    )
    OLLAMA_KEEP_ALIVE: str = Field(default="3m", description="Keep RAM-only Ollama weights warm strictly when offline for 3 minutes")

    # Legacy compatibility model names
    MODEL_TIER0_CLOUD: str = Field(default="gemini-3.5-flash-lite", description="Legacy Tier-0 cloud model alias")
    MODEL_TIER1_VISION: str = Field(default="ultron-vision", description="Hardware-tuned 4GB VRAM vision model")
    MODEL_TIER2_CODER: str = Field(default="ultron-coder", description="Hardware-tuned hybrid coder model")
    MODEL_EMBEDDING: str = Field(default="nomic-embed-text", description="CPU-pinned vector embedding model")

    # =========================================================================
    # VOICE SYNTHESIS & SECURITY
    # =========================================================================
    ELEVENLABS_API_KEY: str = Field(default="", description="Optional ElevenLabs API key")
    ELEVENLABS_VOICE_ID_AI: str = Field(
        default="cgSgspJ2msm6clMCkdW9",
        description="ElevenLabs voice ID for Ai Hoshino",
    )
    TTS_MODE: str = Field(
        default="free_unlimited",
        description="Voice mode: 'free_unlimited' (Kokoro/Edge-TTS), 'smart_hybrid', or 'elevenlabs_priority'",
    )
    ELEVENLABS_RESERVE_FLOOR: int = Field(default=400)
    ELEVENLABS_MAX_CHARS_PER_TURN: int = Field(default=450)
    PIN_SHA256: str = Field(
        default="03ac674216f3e15c761ee1a5e255f067953623c8b388b4459e13f978d7c846f4",
        description="SHA-256 hash of human-in-the-loop authorization PIN (default: '1234')",
    )

    # =========================================================================
    # WORKSPACE & STORAGE PATHS
    # =========================================================================
    WORKSPACE_DIR: Path = Field(
        default=PROJECT_ROOT / "workspace",
        description="Safe sandboxed directory for user projects and dynamic skills",
    )
    DATA_ROOT: Path = Field(
        default=PROJECT_ROOT / "data",
        description="Root dynamic data storage directory on SSD",
    )

    @field_validator("WORKSPACE_DIR", "DATA_ROOT", mode="before")
    @classmethod
    def _resolve_stale_path(cls, value: object) -> Path:
        p = Path(str(value)) if value else PROJECT_ROOT / "data"
        # Self-heal legacy path if Desktop\ULTRON AI assistance does not exist
        if not p.exists() and "Desktop\\ULTRON AI assistance" in str(p):
            suffix = str(p).split("Desktop\\ULTRON AI assistance", 1)[-1].lstrip("\\/")
            return PROJECT_ROOT / suffix if suffix else PROJECT_ROOT
        return p

    # =========================================================================
    # RYZEN 7 7435HS ASYMMETRIC CORE PINNING (16 LOGICAL THREADS)
    # =========================================================================
    AFFINITY_AUDIO_THREADS: List[int] = Field(default=[0, 1, 2, 3])
    AFFINITY_VISION_THREADS: List[int] = Field(default=[4, 5, 6, 7])
    AFFINITY_COMPUTE_THREADS: List[int] = Field(default=[8, 9, 10, 11, 12, 13, 14, 15])

    # =========================================================================
    # RTX 3050 4GB VRAM BUDGET & NVML WATCHDOG THRESHOLDS
    # =========================================================================
    VRAM_MAX_TOTAL_MB: int = Field(default=4096, description="Physical GDDR6 VRAM ceiling")
    VRAM_BUDGET_CAP_MB: int = Field(default=1638, description="Low-VRAM allocation cap (-1 GB VRAM -> DDR5 RAM)")
    VRAM_STAGE1_FREE_MB: int = Field(default=450, description="Stage 1: evict Ollama & clear CUDA cache")
    VRAM_STAGE2_FREE_MB: int = Field(default=250, description="Stage 2: migrate Whisper CUDA -> CPU INT8")
    WHISPER_VRAM_MIN_FREE_MB: int = Field(default=1600, description="Use base.en if startup free VRAM < 1600 MB")
    VRAM_POLL_INTERVAL_SEC: float = Field(default=2.0, description="NVML watchdog poll cadence")

    # Legacy Governor Compat Constants (-1 GB VRAM -> 16GB DDR5 RAM policy)
    VRAM_HIGH_WATERMARK_MB: int = Field(default=2560)
    VRAM_HARD_CEILING_MB: int = Field(default=2560)
    VRAM_MIN_FREE_HEADROOM_MB: int = Field(default=1536)
    RAM_OFFLOAD_CPU_THREADS: int = Field(default=14)
    MEMORY_STRATEGY: str = Field(default="ram_first_low_vram")
    PREFER_SYSTEM_RAM: bool = Field(default=True)
    VRAM_SOFT_TARGET_MB: int = Field(default=512)
    MAX_VRAM_TARGET_USAGE_MB: int = Field(default=1638)
    CODER_MAX_GPU_LAYERS: int = Field(default=0)
    VISION_MAX_GPU_LAYERS: int = Field(default=0)
    AUTO_UNLOAD_VRAM_AFTER_QUERY: bool = Field(default=True)

    # =========================================================================
    # STORAGE QUOTAS (< 20.0 GB)
    # =========================================================================
    STORAGE_CAP_GB: float = Field(default=20.0)
    STORAGE_HIGH_WATERMARK_GB: float = Field(default=18.0)
    STORAGE_LOW_WATERMARK_GB: float = Field(default=14.0)
    BUCKET_FRAMES_MAX_MB: int = Field(default=2560)
    BUCKET_SANDBOX_MAX_MB: int = Field(default=1536)
    BUCKET_MEMORY_MAX_MB: int = Field(default=768)
    BUCKET_SECURITY_MAX_MB: int = Field(default=256)

    # =========================================================================
    # AUDIO, VAD, STT & VISION PARAMETERS
    # =========================================================================
    AUDIO_SAMPLE_RATE: int = Field(default=16000)
    AUDIO_CHANNELS: int = Field(default=1)
    PREROLL_MS: int = Field(default=510, description="Lock-free pre-roll audio ring buffer in ms")
    SILERO_FRAME_MS: int = Field(default=30, description="Silero VAD frame size in ms (480 samples)")
    STT_PARTIAL_INTERVAL_MS: int = Field(default=120, description="LocalAgreement-2 live word emit interval")
    WAKE_WORD_PHRASE: str = Field(default="ultron")
    STOP_WORD_KEYWORDS: List[str] = Field(
        default=["stop", "abort", "halt", "override", "cancel"],
    )

    PRIMARY_CAM_NAME: str = Field(default="External 1080p Webcam")
    FAILOVER_CAM_NAME: str = Field(default="Internal ASUS 720p Webcam")
    PRIMARY_CAM_RESOLUTION: Tuple[int, int] = Field(default=(1920, 1080))
    GESTURE_CAM_RESOLUTION: Tuple[int, int] = Field(default=(1280, 720))
    GESTURE_TARGET_FPS: int = Field(default=60)
    GESTURE_CV_DOWNSCALE: Tuple[int, int] = Field(default=(640, 360))

    HUD_UPDATE_INTERVAL_MS: int = Field(default=16, description="60 FPS HUD refresh rate")
    GESTURE_HUD_WIDTH: int = Field(default=380, description="Default Side-Docked Gesture Camera HUD width (Preset M)")
    GESTURE_HUD_HEIGHT: int = Field(default=214, description="Default Side-Docked Gesture Camera HUD height (Preset M)")
    GESTURE_HUD_DOCK_SIDE: str = Field(default="right", description="Gesture Camera HUD screen dock edge ('right' | 'left')")
    GESTURE_HUD_MIN_WIDTH: int = Field(default=200)
    GESTURE_HUD_MIN_HEIGHT: int = Field(default=120)
    GESTURE_HUD_MAX_WIDTH: int = Field(default=960)
    GESTURE_HUD_MAX_HEIGHT: int = Field(default=540)
    WIN32_RAM_TRIM_INTERVAL_SEC: int = Field(default=300)

    def get_groq_keys(self) -> List[str]:
        """Returns all non-empty Groq API keys in deterministic priority order."""
        raw = [
            self.GROQ_API_KEY_1,
            self.GROQ_API_KEY_2,
            self.GROQ_API_KEY_3,
            os.environ.get("GROQ_API_KEY", ""),
        ]
        for k_name in sorted(os.environ.keys()):
            if k_name.startswith("GROQ_API_KEY_"):
                raw.append(os.environ.get(k_name, ""))
        seen: List[str] = []
        for key in raw:
            k = (key or "").strip()
            if k and k not in seen:
                seen.append(k)
        return seen

    def get_google_keys(self) -> List[str]:
        """Returns all non-empty Google Gemini API keys in deterministic priority order."""
        raw = [
            self.GOOGLE_API_KEY_1,
            self.GOOGLE_API_KEY_2,
            self.GOOGLE_API_KEY_3,
            self.GEMINI_API_KEY,
            os.environ.get("GOOGLE_API_KEY", ""),
        ]
        for k_name in sorted(os.environ.keys()):
            if k_name.startswith("GOOGLE_API_KEY_"):
                raw.append(os.environ.get(k_name, ""))
        seen: List[str] = []
        for key in raw:
            k = (key or "").strip()
            if k and k not in seen:
                seen.append(k)
        return seen


settings = UltronSettings()

if not settings.GEMINI_API_KEY and settings.GOOGLE_API_KEY_1:
    settings.GEMINI_API_KEY = settings.GOOGLE_API_KEY_1

settings.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
settings.DATA_ROOT.mkdir(parents=True, exist_ok=True)


def _gesture_hud_prefs_path() -> Path:
    return settings.DATA_ROOT / "gesture_hud_prefs.json"


def load_gesture_hud_prefs() -> Dict[str, Any]:
    """Loads persisted gesture camera HUD width, height, and dock side cleanly."""
    p = _gesture_hud_prefs_path()
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                w = max(settings.GESTURE_HUD_MIN_WIDTH, min(settings.GESTURE_HUD_MAX_WIDTH, int(raw.get("width", settings.GESTURE_HUD_WIDTH))))
                h = max(settings.GESTURE_HUD_MIN_HEIGHT, min(settings.GESTURE_HUD_MAX_HEIGHT, int(raw.get("height", settings.GESTURE_HUD_HEIGHT))))
                side = str(raw.get("dock_side", settings.GESTURE_HUD_DOCK_SIDE)).strip().lower()
                if side not in ("left", "right"):
                    side = "right"
                settings.GESTURE_HUD_WIDTH = w
                settings.GESTURE_HUD_HEIGHT = h
                settings.GESTURE_HUD_DOCK_SIDE = side
                return {"width": w, "height": h, "dock_side": side}
        except Exception:
            pass
    return {
        "width": int(settings.GESTURE_HUD_WIDTH),
        "height": int(settings.GESTURE_HUD_HEIGHT),
        "dock_side": str(settings.GESTURE_HUD_DOCK_SIDE),
    }


def save_gesture_hud_prefs(width: int, height: int, dock_side: Optional[str] = None) -> Dict[str, Any]:
    """Updates `settings` in-place and persists gesture HUD geometry across restarts."""
    w = max(settings.GESTURE_HUD_MIN_WIDTH, min(settings.GESTURE_HUD_MAX_WIDTH, int(width)))
    h = max(settings.GESTURE_HUD_MIN_HEIGHT, min(settings.GESTURE_HUD_MAX_HEIGHT, int(height)))
    side = str(dock_side if dock_side is not None else settings.GESTURE_HUD_DOCK_SIDE).strip().lower()
    if side not in ("left", "right"):
        side = "right"
    settings.GESTURE_HUD_WIDTH = w
    settings.GESTURE_HUD_HEIGHT = h
    settings.GESTURE_HUD_DOCK_SIDE = side
    data = {"width": w, "height": h, "dock_side": side}
    try:
        _gesture_hud_prefs_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass
    return data
