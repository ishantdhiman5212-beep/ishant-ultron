"""
OMEGA-SPEC v5.0 Runtime Unification & End-to-End Integration Verification Suite:
Tests live wiring across:
1. Phonetic healing + streaming partial transcript state updates in main.py / wake_word_daemon
2. Compound DAG planner + Kahn executor + Win32 foreground polling + Browser CDP fallback
   through `omni_orchestrator.execute_directive` for both Ultron & Ai Hoshino personas
3. Live `GestureControllerManager` start/stop/toggle, two-finger vertical scroll &
   horizontal swipe tab switching, and Desktop UI + voice gesture toggle integration
4. Headless Ollama daemon auto-start failover (`ensure_ollama_running`)
"""

from __future__ import annotations

import os
import sys
import urllib.error
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ULTRON_DISABLE_PAID_TTS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from agent.omni_orchestrator import omni_orchestrator
from automation.app_indexer import app_indexer
from automation.browser_cdp import browser_cdp
from automation.win32_input import win32_input
from brain.dag_planner import ToolName, dag_planner
from brain.model_arbitrator import ensure_ollama_running
from brain.reflex_router import reflex_router
from config.persona import persona
from core.state_machine import AgentState, state_machine
from core.state_store import state_store
from main import UltronSupervisor
from vision_gesture.gesture_controller import GestureControllerManager
from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM
from voice.phonetic_corrector import phonetic_corrector


def test_phonetic_healing_and_voice_utterance_live_wiring() -> None:
    noisy = "actually lets start with crome then serach yutube on it then change tab"
    healed = phonetic_corrector.heal(noisy).lower()
    assert "chrome" in healed
    assert "search" in healed
    assert "youtube" in healed
    assert "ai hoshino" in phonetic_corrector.heal("switch to eye hashino").lower()

    # Verify handle_voice_utterance heals phonetic STT output BEFORE dispatching
    sup = UltronSupervisor()
    state_machine.transition_to(AgentState.STANDBY, reason="e2e test ready")
    captured: List[str] = []
    with (
        patch("main.whisper_stt.transcribe_audio_array", return_value="open crome and serach yutube"),
        patch.object(sup, "execute_user_directive", side_effect=lambda g: captured.append(g)),
    ):
        sup.handle_voice_utterance(np.ones(3200, dtype=np.float32), state_before=AgentState.STANDBY)

    assert len(captured) == 1
    assert "chrome" in captured[0].lower()
    assert "search" in captured[0].lower()
    assert "youtube" in captured[0].lower()


def test_compound_dag_and_reflex_live_execution_both_personas() -> None:
    utterance = "actually lets start with crome then serach yutube on it then change tab"
    healed = phonetic_corrector.heal(utterance)

    # Reflex router must NOT hijack compound utterance
    assert reflex_router.route(healed).matched is False

    # ConversationalDAGPlanner compiles all 3 steps sequentially
    plan = dag_planner.compile(healed, allow_llm=False)
    assert [n.tool_name for n in plan.dag_nodes] == [
        ToolName.APP_LAUNCH_OR_FOCUS,
        ToolName.BROWSER_SEARCH,
        ToolName.BROWSER_TAB_CONTROL,
    ]
    assert plan.dag_nodes[1].depends_on == [1]
    assert plan.dag_nodes[2].depends_on == [2]

    # Live execution through OmniOrchestrator for BOTH Ultron & Ai Hoshino personas
    for p_mode in ("ultron", "anime_girl"):
        persona.set_persona(p_mode)
        events: List[str] = []
        with (
            patch.object(
                app_indexer,
                "launch_or_focus",
                side_effect=lambda app: (events.append(f"launch:{app}"), {"success": True, "foreground_exe": "chrome.exe", "source": "start_menu", "message": f"Launched {app}"})[1],
            ),
            patch.object(browser_cdp, "is_cdp_available", return_value=False),
            patch.object(win32_input, "force_foreground_window", return_value=True) as mock_fg,
            patch("webbrowser.open_new_tab", side_effect=lambda u: (events.append(f"url:{u}"), True)[1]),
            patch.object(win32_input, "send_hotkey", side_effect=lambda k: (events.append(f"hotkey:{'+'.join(k)}"), True)[1]),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            res = omni_orchestrator.execute_directive(utterance, origin_source="voice_stt")

        assert res.success is True, f"Failed for persona {p_mode}: {res.message}"
        assert events == [
            "launch:chrome",
            "url:https://www.youtube.com",
            "hotkey:ctrl+tab",
        ], f"Unexpected execution trace: {events}"
        assert mock_fg.called

        # Single-step reflex fast-path through OmniOrchestrator
        with (
            patch.object(browser_cdp, "is_cdp_available", return_value=False),
            patch.object(win32_input, "force_foreground_window", return_value=True),
            patch.object(win32_input, "send_hotkey", return_value=True) as mock_hot,
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            res_tab = omni_orchestrator.execute_directive("change tab", origin_source="voice_stt")
        assert res_tab.success is True
        mock_hot.assert_called_with(["ctrl", "tab"])

    persona.set_persona("ultron")


def _two_finger_hand(x: float, y: float) -> List[Tuple[float, float, float]]:
    pts = [(x, y + 0.14, 0.0) for _ in range(21)]
    pts[0] = (x, y + 0.18, 0.0)   # Wrist
    pts[2] = (x - 0.04, y + 0.04, 0.0)
    pts[5] = (x, y, 0.0)
    pts[9] = (x + 0.02, y - 0.01, 0.0)
    pts[4] = (x - 0.10, y + 0.05, 0.0)   # Thumb open wide away from index/middle
    pts[6] = (x, y - 0.05, 0.0)          # Index PIP
    pts[8] = (x, y - 0.16, 0.0)          # Index tip extended
    pts[10] = (x + 0.03, y - 0.05, 0.0)  # Middle PIP
    pts[12] = (x + 0.03, y - 0.16, 0.0)  # Middle tip side-by-side & extended
    pts[14] = (x + 0.05, y + 0.04, 0.0)  # Ring PIP
    pts[16] = (x + 0.05, y + 0.10, 0.0)  # Ring curled below PIP
    return pts


def test_gesture_controller_scroll_swipe_and_voice_ui_toggles() -> None:
    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
    out0 = fsm.update([_two_finger_hand(0.50, 0.50)], timestamp=0.0)
    assert out0.state == GestureStateEnum.SCROLLING

    # Vertical upward motion -> scroll_up
    out_scroll = fsm.update([_two_finger_hand(0.50, 0.44)], timestamp=0.10)
    assert out_scroll.state == GestureStateEnum.SCROLLING
    assert out_scroll.event == "scroll_up"
    assert out_scroll.scroll_clicks > 0

    # Horizontal rightward two-finger swipe -> tab_next
    out_swipe = fsm.update([_two_finger_hand(0.62, 0.44)], timestamp=0.80)
    assert out_swipe.event == "tab_next"

    # Controller dispatches scroll & Ctrl+Tab via Win32InputInjector + manages lifecycle
    mgr = GestureControllerManager(inject_os_input=True)
    with (
        patch.object(win32_input, "send_hotkey", return_value=True) as mock_hk,
        patch.object(win32_input, "scroll", return_value=True) as mock_sc,
    ):
        mgr.handle_frame_output(out_scroll)
        mgr.handle_frame_output(out_swipe)
        assert mock_sc.called
        mock_hk.assert_called_with(["ctrl", "tab"])

    assert mgr.start(start_tracker_process=False) is True
    assert mgr.is_running is True
    assert state_store.snapshot().gesture.enabled is True
    assert mgr.toggle(start_tracker_process=False) is False
    assert mgr.is_running is False
    assert state_store.snapshot().gesture.enabled is False

    # Voice command toggles via OmniOrchestrator (no real webcam required)
    with (
        patch("agent.omni_orchestrator.gesture_controller_manager.start", return_value=True) as mock_on,
        patch("agent.omni_orchestrator.gesture_controller_manager.stop", return_value=True) as mock_off,
        patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
    ):
        res_on = omni_orchestrator.execute_directive("turn on hand gestures", origin_source="voice_stt")
        res_off = omni_orchestrator.execute_directive("stop hand gestures", origin_source="voice_stt")
    assert res_on.success and mock_on.called
    assert res_off.success and mock_off.called


def test_ollama_auto_start_failover() -> None:
    calls = {"tags": 0}

    def fake_urlopen(req, timeout=0.6):
        calls["tags"] += 1
        if calls["tags"] <= 2:
            raise urllib.error.URLError("connection refused")
        resp = MagicMock()
        resp.status = 200
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda s, *a: False
        return resp

    with (
        patch("brain.model_arbitrator.urllib.request.urlopen", side_effect=fake_urlopen),
        patch("brain.model_arbitrator.shutil.which", return_value="ollama"),
        patch("brain.model_arbitrator.subprocess.Popen") as mock_popen,
        patch("brain.model_arbitrator.time.sleep", return_value=None),
    ):
        ok = ensure_ollama_running(host="http://127.0.0.1:11434", timeout_sec=3.0)

    assert ok is True
    assert mock_popen.called
    cmd_args = mock_popen.call_args.args[0]
    assert "serve" in cmd_args


def test_desktop_gui_gesture_toggle_button_both_personas() -> None:
    from PySide6.QtWidgets import QApplication
    from desktop_app import UltronDesktopApp

    app = QApplication.instance() or QApplication([])
    sup = UltronSupervisor()
    win = UltronDesktopApp(sup)
    try:
        assert "OFF" in win.ultron_view.btn_gestures.text()
        assert "OFF" in win.ai_view.btn_gestures.text()

        with (
            patch("desktop_app.gesture_controller_manager.toggle", side_effect=[True, False]),
        ):
            win._toggle_hand_gestures()
            assert "ON" in win.ultron_view.btn_gestures.text()
            assert "ON" in win.ai_view.btn_gestures.text()

            win._toggle_hand_gestures()
            assert "OFF" in win.ultron_view.btn_gestures.text()
            assert "OFF" in win.ai_view.btn_gestures.text()
    finally:
        win.close()
        app.processEvents()

