"""Core OMEGA-SPEC v5.0 infrastructure package."""

from __future__ import annotations

from core.config import PROJECT_ROOT, UltronSettings, settings
from core.event_bus import EventBus, EventPriority, UltronEvent, event_bus
from core.shm_bridge import HandLandmarkSnapshot, ShmAudioRingBuffer, ShmVisionTelemetryBuffer
from core.state_store import StateStore, WorldState, state_store
from core.telemetry import StageTelemetry, telemetry
from core.vram_guard import EVENT_VRAM_PRESSURE_HIGH, VRAMGuard, VRAMSnapshot, vram_guard

__all__ = [
    "PROJECT_ROOT",
    "UltronSettings",
    "settings",
    "EventBus",
    "EventPriority",
    "UltronEvent",
    "event_bus",
    "HandLandmarkSnapshot",
    "ShmAudioRingBuffer",
    "ShmVisionTelemetryBuffer",
    "StateStore",
    "WorldState",
    "state_store",
    "StageTelemetry",
    "telemetry",
    "EVENT_VRAM_PRESSURE_HIGH",
    "VRAMGuard",
    "VRAMSnapshot",
    "vram_guard",
]
