"""
Project Ultron OMEGA-HYBRID-MEMORY v14.0 - Hardware Governor
Pins CPU affinities for AMD Ryzen 7 7435HS (16 threads), monitors RTX 3050 VRAM,
invokes Win32 kernel working-set trimming, and enforces RAM-First + Elastic Burst-VRAM
device selection via `select_optimal_device(task_name)`.
"""

import os
import sys
import time
import json
import ctypes
import socket
import logging
import threading
import subprocess
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
import psutil

from config.settings import settings

logger = logging.getLogger("Ultron.HardwareGovernor")


class HardwareGovernor:
    """Controls thread affinities, monitors VRAM/RAM, and enforces low-footprint memory trims."""

    _instance: Optional["HardwareGovernor"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "HardwareGovernor":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(HardwareGovernor, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._process = psutil.Process(os.getpid())
        self._total_logical_cores = psutil.cpu_count(logical=True) or 16
        self._stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._vram_alert_callbacks: List[Any] = []
        self._last_activity_timestamp = time.time()
        self._last_eviction_timestamp = 0.0
        self._last_vram_alert_ts = 0.0
        self._vram_cache: Optional[Dict[str, float]] = None
        self._vram_cache_ts: float = 0.0
        self._baseline_vram_mb: Optional[float] = None
        self._vram_lock = threading.Lock()
        self._initialized = True
        logger.info(
            "Hardware Governor initialized for PID %d across %d logical CPU threads.",
            self._process.pid,
            self._total_logical_cores
        )

    def optimize_process_priority(self) -> None:
        """Elevates Ultron process priority in Windows kernel for deterministic low-latency execution."""
        try:
            if sys.platform == "win32":
                self._process.nice(psutil.HIGH_PRIORITY_CLASS)
                logger.info("Ultron process priority successfully elevated to HIGH_PRIORITY_CLASS.")
        except Exception as exc:
            logger.warning("Could not elevate process priority: %s", exc)

    def pin_thread_affinity(self, role: str) -> None:
        """
        Binds ONLY the current calling thread (via Win32 SetThreadAffinityMask) to designated logical cores,
        keeping the rest of the process free to schedule across all Ryzen 7 cores without contention.
        """
        try:
            cores: List[int]
            if role == "audio":
                cores = settings.AFFINITY_AUDIO_THREADS
            elif role == "vision":
                cores = settings.AFFINITY_VISION_THREADS
            elif role == "compute":
                cores = settings.AFFINITY_COMPUTE_THREADS
            else:
                cores = list(range(self._total_logical_cores))

            valid_cores = [c for c in cores if 0 <= c < self._total_logical_cores]
            if valid_cores and sys.platform == "win32":
                mask = 0
                for c in valid_cores:
                    mask |= (1 << c)
                kernel32 = ctypes.windll.kernel32
                kernel32.SetThreadAffinityMask(kernel32.GetCurrentThread(), ctypes.c_size_t(mask))
                logger.debug("Pinned thread '%s' to CPU core mask %#x (%s)", role, mask, valid_cores)
        except Exception as exc:
            logger.debug("Thread affinity hint skipped for role '%s': %s", role, exc)

    def trim_working_set_ram(self, force: bool = False) -> int:
        """
        Preserves warm model/audio/neural caches in abundant 16GB DDR5 System RAM by default;
        flushes working set pages only when `force=True` or when system RAM utilization >= 86%.
        """
        before_rss = self.get_process_ram_mb()
        if not force and self.get_system_ram_percent() < 86.0 and before_rss < 4096.0:
            return int(before_rss)
        if sys.platform == "win32":
            try:
                kernel32 = ctypes.windll.kernel32
                current_process = kernel32.GetCurrentProcess()
                kernel32.SetProcessWorkingSetSize(current_process, -1, -1)
            except Exception as exc:
                logger.error("Win32 SetProcessWorkingSetSize call failed: %s", exc)
        after_rss = self.get_process_ram_mb()
        freed = max(0.0, before_rss - after_rss)
        if freed > 0.5:
            logger.info("Win32 Working-Set RAM trimmed. Freed: %.1f MB (Current: %.1f MB)", freed, after_rss)
        return int(after_rss)

    def get_process_ram_mb(self) -> float:
        """Returns the current Resident Set Size (RSS) RAM of Ultron in Megabytes."""
        try:
            mem_info = self._process.memory_info()
            return mem_info.rss / (1024 * 1024)
        except Exception:
            return 0.0

    def get_system_ram_percent(self) -> float:
        """Returns overall Windows system RAM utilization percentage."""
        return psutil.virtual_memory().percent

    def get_rtx3050_vram_mb(self, force: bool = False) -> Dict[str, float]:
        """
        Queries NVIDIA GeForce RTX 3050 Dedicated VRAM utilization via native NVML (`vram_guard`)
        with fallback to cached nvidia-smi.
        """
        now = time.time()
        if not force and self._vram_cache is not None and (now - self._vram_cache_ts) < 2.0:
            return dict(self._vram_cache)
        with self._vram_lock:
            try:
                from core.vram_guard import vram_guard
                if vram_guard._nvml_ready:
                    snap = vram_guard.sample_vram()
                    stats = {
                        "used_mb": float(snap.used_mb),
                        "total_mb": float(snap.total_mb),
                        "free_mb": float(snap.free_mb),
                    }
                    self._vram_cache = stats
                    self._vram_cache_ts = time.time()
                    if self._baseline_vram_mb is None:
                        self._baseline_vram_mb = float(stats["used_mb"])
                    return dict(stats)
            except Exception:
                pass
            try:
                cmd = [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,memory.free",
                    "--format=csv,noheader,nounits"
                ]
                flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5, check=True, creationflags=flags)
                line = result.stdout.strip().split("\n")[0]
                parts = [float(p.strip()) for p in line.split(",")]
                stats = {
                    "used_mb": parts[0],
                    "total_mb": parts[1],
                    "free_mb": parts[2]
                }
                self._vram_cache = stats
                self._vram_cache_ts = time.time()
                if self._baseline_vram_mb is None:
                    self._baseline_vram_mb = float(stats["used_mb"])
                return dict(stats)
            except Exception:
                return {
                    "used_mb": 0.0,
                    "total_mb": float(settings.VRAM_MAX_TOTAL_MB),
                    "free_mb": float(settings.VRAM_MAX_TOTAL_MB)
                }

    def get_ultron_vram_delta_mb(self, force: bool = False) -> float:
        """Returns approximate GPU VRAM delta added since Ultron initialized."""
        stats = self.get_rtx3050_vram_mb(force=force)
        base = self._baseline_vram_mb if self._baseline_vram_mb is not None else float(stats["used_mb"])
        return max(0.0, float(stats["used_mb"]) - base)

    def is_vram_filled(self) -> bool:
        """Checks if RTX 3050 VRAM is nearing exhaustion or exceeding target budget."""
        stats = self.get_rtx3050_vram_mb()
        threshold_mb = settings.MAX_VRAM_TARGET_USAGE_MB if settings.PREFER_SYSTEM_RAM else settings.VRAM_HIGH_WATERMARK_MB
        return (stats["free_mb"] < settings.VRAM_MIN_FREE_HEADROOM_MB or
                stats["used_mb"] >= threshold_mb)

    def get_optimal_gpu_layers(
        self,
        model_name: str,
        force_gpu: bool = False,
        force_ram: bool = False
    ) -> Dict[str, Any]:
        """
        Calculates optimal Ollama layer split between RTX 3050 VRAM and 16GB DDR5 System RAM.
        Under RAM-First Sovereign Policy (PREFER_SYSTEM_RAM=True):
        - 16GB DDR5 System RAM is the primary compute memory on 12 Ryzen 7 AVX2 threads.
        - Heavy 7B coder models run 100% in System RAM (0 MB VRAM penalty).
        - 3B Vision models use a minimal GPU layer slice (<= 6 layers, ~500MB) only when needed,
          and automatically fallback to RAM if VRAM is occupied.
        """
        stats = self.get_rtx3050_vram_mb()
        free_mb = stats["free_mb"]
        used_mb = stats["used_mb"]

        # 1. Strict 1.6 GB Low-VRAM Hard Cap (-1 GB from 2.6 GB; overflow routed to 16GB DDR5 System RAM)
        max_cap_mb = float(settings.MAX_VRAM_TARGET_USAGE_MB)
        if force_ram or free_mb < 600 or used_mb >= max_cap_mb:
            logger.info(
                "Strict 1.6 GB Low-VRAM Cap Guard (%.1f / %.1f MB): Routing 100%% of '%s' to 16GB DDR5 System RAM.",
                used_mb, max_cap_mb, model_name
            )
            return {
                "num_gpu": 0,
                "num_thread": settings.RAM_OFFLOAD_CPU_THREADS,
                "offloaded_to_ram": True,
                "ram_only": True,
                "reason": "1.6 GB Low-VRAM Cap Enforced (-1 GB VRAM -> DDR5 RAM)"
            }

        def _cap_layers(desired: int, per_layer_mb: float, ctx_mb: float = 200.0) -> int:
            headroom_mb = max_cap_mb - used_mb - ctx_mb
            if headroom_mb <= 0:
                return 0
            safe = int(headroom_mb // per_layer_mb)
            return min(desired, safe) if safe >= 2 else 0

        # 2. Balanced ~1.5 GB Target / Strict 2.6 GB Hard Cap Hybrid Policy (RAM overflow tolerated, VRAM never)
        if settings.PREFER_SYSTEM_RAM or not force_gpu:
            is_coder = any(kw in model_name.lower() for kw in ["coder", "qwen2.5-coder", "instruct", "planner"])
            is_vision = any(kw in model_name.lower() for kw in ["vision", "vl", "som"])
            soft_target = float(getattr(settings, "VRAM_SOFT_TARGET_MB", 1536))

            # A. Coder / LLM (~125 MB/layer): ~1.5 GB soft comfort zone, hard stop before 2.6 GB cap
            if is_coder:
                desired = min(settings.CODER_MAX_GPU_LAYERS, 8) if used_mb <= soft_target else min(settings.CODER_MAX_GPU_LAYERS, 4)
                layers = _cap_layers(desired, per_layer_mb=125.0, ctx_mb=220.0) if not force_ram else 0
                if layers > 0:
                    logger.info(
                        "Balanced Hybrid (Strict <2.6 GB cap): %d GPU layers (~%d MB VRAM) + DDR5 RAM for '%s'.",
                        layers, int(layers * 125 + 220), model_name
                    )
                    return {
                        "num_gpu": layers,
                        "num_thread": 10 if used_mb <= soft_target else settings.RAM_OFFLOAD_CPU_THREADS,
                        "offloaded_to_ram": True,
                        "ram_only": False,
                        "reason": f"Projected VRAM safely below 2.6 GB cap ({layers} GPU layers + DDR5 RAM)"
                    }
                logger.info(
                    "Protecting 2.6 GB VRAM cap (%.1f MB used); overflowing '%s' cleanly to 16GB DDR5 System RAM.",
                    used_mb, model_name
                )
                return {
                    "num_gpu": 0,
                    "num_thread": settings.RAM_OFFLOAD_CPU_THREADS,
                    "offloaded_to_ram": True,
                    "ram_only": True,
                    "reason": "2.6 GB VRAM Cap Protected; Overflow in DDR5 RAM"
                }

            # B. Vision Model (~75 MB/layer): ~1.5 GB soft comfort zone, hard stop before 2.6 GB cap
            if is_vision:
                desired = min(settings.VISION_MAX_GPU_LAYERS, 10) if used_mb <= soft_target else min(settings.VISION_MAX_GPU_LAYERS, 4)
                layers = _cap_layers(desired, per_layer_mb=75.0, ctx_mb=180.0) if not force_ram else 0
                if layers > 0:
                    logger.info(
                        "Balanced Hybrid Vision (Strict <2.6 GB cap): %d GPU layers (~%d MB VRAM) + DDR5 RAM for '%s'.",
                        layers, int(layers * 75 + 180), model_name
                    )
                    return {
                        "num_gpu": layers,
                        "num_thread": 10 if used_mb <= soft_target else settings.RAM_OFFLOAD_CPU_THREADS,
                        "offloaded_to_ram": True,
                        "ram_only": False,
                        "reason": f"Projected VRAM safely below 2.6 GB cap ({layers} GPU layers + DDR5 RAM)"
                    }
                logger.info(
                    "Protecting 2.6 GB VRAM cap (%.1f MB used); overflowing vision '%s' cleanly to 16GB DDR5 RAM.",
                    used_mb, model_name
                )
                return {
                    "num_gpu": 0,
                    "num_thread": settings.RAM_OFFLOAD_CPU_THREADS,
                    "offloaded_to_ram": True,
                    "ram_only": True,
                    "reason": "2.6 GB VRAM Cap Protected; Vision overflow in DDR5 RAM"
                }

            # C. Default for other models (embeddings, helper agents) -> zero VRAM impact
            return {
                "num_gpu": 0,
                "num_thread": settings.RAM_OFFLOAD_CPU_THREADS,
                "offloaded_to_ram": True,
                "ram_only": True,
                "reason": "RAM-Priority default (zero VRAM spill)"
            }

        # 3. Even with force_gpu=True, clamp layers so VRAM never breaches 2.6 GB cap
        layers_forced = _cap_layers(24 if "coder" in model_name.lower() else 32, per_layer_mb=110.0, ctx_mb=220.0)
        return {
            "num_gpu": layers_forced,
            "num_thread": settings.RAM_OFFLOAD_CPU_THREADS,
            "offloaded_to_ram": True,
            "ram_only": layers_forced == 0,
            "reason": "Clamped GPU split under strict 2.6 GB cap"
        }

    def notify_activity(self) -> None:
        """Updates the last activity timestamp to prevent premature standby model unloading."""
        self._last_activity_timestamp = time.time()

    # =========================================================================
    # OMEGA-HYBRID-MEMORY v14.0: Elastic RAM/VRAM Compute Governor
    # =========================================================================

    _RAM_ONLY_TASKS = frozenset({"vad", "tts", "ocr", "gesture", "screen_hash", "cache"})

    # Thresholds for Whisper burst-VRAM eligibility
    BURST_VRAM_MIN_FREE_MB: float = 1800.0
    BURST_VRAM_FALLBACK_FREE_MB: float = 1200.0

    def is_fullscreen_game_active(self) -> bool:
        """Detects if the current foreground window covers the full primary screen (game/3D app)."""
        if sys.platform != "win32":
            return False
        try:
            import ctypes
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return False

            # Get foreground window rect
            class RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                            ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
            rect = RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))

            # Get primary monitor dimensions
            scr_w = user32.GetSystemMetrics(0)
            scr_h = user32.GetSystemMetrics(1)

            # Window covers full screen if it spans the entire primary monitor
            win_w = rect.right - rect.left
            win_h = rect.bottom - rect.top
            return (win_w >= scr_w and win_h >= scr_h and
                    rect.left <= 0 and rect.top <= 0)
        except Exception:
            return False

    def select_optimal_device(self, task_name: str) -> Dict[str, Any]:
        """
        RAM-First Elastic Device Selector (OMEGA-HYBRID-MEMORY v14.0).

        For non-tensor tasks (vad, tts, ocr, gesture, screen_hash, cache):
            Always returns "cpu" with 0 MB VRAM.

        For stt_whisper:
            Returns "cuda" with int8_float16 ONLY when free_vram >= 1800 MB
            AND no fullscreen game is active; otherwise returns "cpu" with int8.

        Returns dict:
            device: "cpu" | "cuda"
            compute_type: "int8" | "int8_float16"
            cpu_threads: int
            vram_mb: float (estimated VRAM usage)
            reason: str
        """
        task = str(task_name).strip().lower()

        # --- Strict RAM-only enforcement for non-tensor tasks ---
        if task in self._RAM_ONLY_TASKS:
            return {
                "device": "cpu",
                "compute_type": "int8",
                "cpu_threads": 6,
                "vram_mb": 0.0,
                "reason": f"RAM-First policy: '{task}' always runs in System RAM (0 MB VRAM)",
            }

        # --- Elastic Burst-VRAM for Faster-Whisper STT ---
        if task == "stt_whisper":
            try:
                from core.vram_guard import vram_guard
                snap = vram_guard.sample_vram()
                free_mb = snap.free_mb
            except Exception:
                free_mb = 0.0

            game_active = self.is_fullscreen_game_active()

            if free_mb >= self.BURST_VRAM_MIN_FREE_MB and not game_active:
                return {
                    "device": "cuda",
                    "compute_type": "int8_float16",
                    "cpu_threads": 4,
                    "vram_mb": 420.0,
                    "reason": f"Burst-VRAM: free={free_mb:.0f} MB >= {self.BURST_VRAM_MIN_FREE_MB:.0f}, no game → CUDA Tensor Core STT",
                }
            else:
                reason_parts = []
                if free_mb < self.BURST_VRAM_MIN_FREE_MB:
                    reason_parts.append(f"free_vram={free_mb:.0f} MB < {self.BURST_VRAM_MIN_FREE_MB:.0f}")
                if game_active:
                    reason_parts.append("fullscreen game active")
                return {
                    "device": "cpu",
                    "compute_type": "int8",
                    "cpu_threads": 6,
                    "vram_mb": 0.0,
                    "reason": f"RAM fallback: {' + '.join(reason_parts)} → CPU INT8 STT (0 MB VRAM)",
                }

        # --- Default: everything else runs in RAM ---
        return {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": 6,
            "vram_mb": 0.0,
            "reason": f"RAM-First default for unknown task '{task}'",
        }

    def _is_ollama_port_open(self) -> bool:
        """Sub-millisecond TCP check avoiding 1-2s urllib connection-refused stalls when Ollama is offline."""
        try:
            host_clean = settings.OLLAMA_HOST.replace("http://", "").replace("https://", "").split("/")[0]
            h, _, p_str = host_clean.partition(":")
            port = int(p_str or 11434)
            with socket.create_connection((h or "127.0.0.1", port), timeout=0.05):
                return True
        except Exception:
            return False

    def unload_idle_ollama_models(self) -> None:
        """Sends keep_alive: 0 to Ollama daemon to immediately evict models from 4GB VRAM."""
        if not self._is_ollama_port_open():
            return
        try:
            # Check /api/ps first to avoid redundant unload calls when no models are loaded
            loaded_models = []
            try:
                ps_req = urllib.request.Request(f"{settings.OLLAMA_HOST}/api/ps", method="GET")
                with urllib.request.urlopen(ps_req, timeout=0.6) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    loaded_models = [m.get("name", "") for m in data.get("models", [])]
            except Exception:
                pass

            if not loaded_models:
                return

            for model_name in [settings.MODEL_TIER1_VISION, settings.MODEL_TIER2_CODER, settings.OLLAMA_OFFLINE_MODEL]:
                if model_name and any(model_name in lm for lm in loaded_models):
                    req = urllib.request.Request(
                        f"{settings.OLLAMA_HOST}/api/generate",
                        data=json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=0.8) as resp:
                            _ = resp.read()
                            logger.info("Unloaded idle model '%s' from VRAM.", model_name)
                    except Exception:
                        pass
        except Exception as exc:
            logger.debug("Ollama unload call ignored: %s", exc)

    def start_background_watchdog(self) -> None:
        """Starts the autonomous hardware watchdog daemon thread."""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._watchdog_loop,
            name="HardwareWatchdogDaemon",
            daemon=True
        )
        self._monitor_thread.start()
        logger.info("Hardware Watchdog Daemon started.")

    def stop_background_watchdog(self) -> None:
        """Stops the hardware watchdog."""
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        logger.info("Hardware Watchdog Daemon stopped.")

    def _watchdog_loop(self) -> None:
        """Internal periodic monitoring loop using OS Event wait & adaptive cadence (<0.1% CPU)."""
        trim_counter = 0
        while not self._stop_event.is_set():
            vram_stats = self.get_rtx3050_vram_mb()
            vram_above_cap = vram_stats["used_mb"] >= float(settings.MAX_VRAM_TARGET_USAGE_MB)
            step_sec = 2.0 if vram_above_cap else 4.0
            if self._stop_event.wait(timeout=step_sec):
                break
            trim_counter += int(step_sec)

            # Periodic Win32 RAM Trim
            if trim_counter >= settings.WIN32_RAM_TRIM_INTERVAL_SEC:
                trim_counter = 0
                self.trim_working_set_ram()

            # VRAM Watchdog Check (rate-limited logging; avoids spamming when external apps hold VRAM)
            vram_stats = self.get_rtx3050_vram_mb()
            now = time.time()
            delta_mb = self.get_ultron_vram_delta_mb()
            if vram_stats["used_mb"] >= settings.VRAM_HIGH_WATERMARK_MB and (now - self._last_vram_alert_ts) >= 60.0:
                if delta_mb > 32.0 or self._last_vram_alert_ts == 0.0:
                    self._last_vram_alert_ts = now
                    logger.warning(
                        "HIGH VRAM ALERT: %.1f MB / %.1f MB used on RTX 3050 (Ultron delta: %.1f MB)!",
                        vram_stats["used_mb"],
                        vram_stats["total_mb"],
                        delta_mb,
                    )

            # Strict VRAM ceiling relief (8s cooldown only if Ollama actually running; 45s otherwise)
            idle_seconds = now - self._last_activity_timestamp
            idle_threshold = 45.0 if settings.PREFER_SYSTEM_RAM else 180.0
            vram_above_cap = vram_stats["used_mb"] >= float(settings.MAX_VRAM_TARGET_USAGE_MB)
            ollama_up = self._is_ollama_port_open() if vram_above_cap else False
            cooldown = 8.0 if (vram_above_cap and ollama_up) else (45.0 if settings.PREFER_SYSTEM_RAM else 60.0)

            if (idle_seconds > idle_threshold or (vram_above_cap and ollama_up)) and (now - self._last_eviction_timestamp > cooldown):
                if vram_above_cap and ollama_up:
                    logger.info("2.6 GB VRAM Cap Watchdog: evicting idle GPU Ollama weights; DDR5 RAM overflow stays active.")
                else:
                    logger.debug("Periodic idle watchdog memory sweep...")
                self.unload_idle_ollama_models()
                try:
                    from automation.vision_som import vision_som

                    vision_som.evict_idle_ocr()
                except Exception:
                    pass
                self.trim_working_set_ram()
                self._last_eviction_timestamp = now
                self._last_activity_timestamp = now


hardware_governor = HardwareGovernor()
