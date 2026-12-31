"""
Project Ultron OMEGA-SPEC v5.0 - Configuration Facade
Re-exports the unified `UltronSettings` and `settings` singleton from `core.config`
so legacy `config.settings` imports and new `core.config` imports share one exact instance.
"""

from __future__ import annotations

from core.config import (
    PROJECT_ROOT,
    UltronSettings,
    load_gesture_hud_prefs,
    save_gesture_hud_prefs,
    settings,
)

__all__ = [
    "PROJECT_ROOT",
    "UltronSettings",
    "settings",
    "load_gesture_hud_prefs",
    "save_gesture_hud_prefs",
]
