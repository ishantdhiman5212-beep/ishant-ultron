"""
OMEGA-OMNISCIENCE v10.0 Verification Suite:
1. Delta-Hash Zero-Work Gate (<3ms check, 0 OCR/UIA scans on identical frames, <50ms dirty-tile update, 0 Cloud LLM calls)
2. Zero-Wait Pre-Indexed Click (<1.0ms RAM lookup + 'Open Steam and open Library in it' wait & Spatial Cache + ballistic click)
3. YouTube Settings + Keyboard Write ('Open settings in YouTube and change the email ID to ishu@test.com')
4. Live Screen Q&A, Cursor Hover Awareness ('Click what my mouse is pointing at'), Strict <=120 Token Budget,
   Zero Sentence Stripping, and Live Vision UI/Voice Toggle for BOTH Ultron & Ai Hoshino personas.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ULTRON_DISABLE_PAID_TTS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.omni_orchestrator import omni_orchestrator
from automation.app_indexer import app_indexer
from automation.gui_agent_loop import gui_agent_loop
from automation.live_screen_observer import (
    LiveScreenObserver,
    LiveScreenScene,
    compute_dhash_64x64,
    hamming_distance,
    live_screen_observer,
)
from automation.ui_spatial_cache import UISpatialCache, ui_spatial_cache
from automation.vision_som import SoMMark, vision_som
from automation.win32_input import win32_input
from automation.win_uia import win_uia
from brain.cognitive_cortex import _TOKEN_DIET_SYS_PROMPT, omega_cortex
from brain.model_arbitrator import BrainResponse, model_arbitrator
from brain.semantic_cache import semantic_cache
from config.persona import persona
from core.state_machine import AgentState, state_machine
from core.state_store import state_store


def _make_textured_frame(seed_val: int, header_bar: bool = False) -> np.ndarray:
    """Builds a deterministic synthetic 720p frame with visual gradient + edges."""
    rng = np.random.default_rng(seed_val)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    x_grad = np.linspace(15, 220, 1280, dtype=np.uint8)
    frame[:, :, 0] = x_grad
    frame[:, :, 1] = np.roll(x_grad, seed_val * 37)
    frame[40:120, 60:900, 2] = 180 if not header_bar else 45
    noise = rng.integers(0, 35, size=(120, 320, 3), dtype=np.uint8)
    frame[10:130, 80:400] = noise
    if header_bar:
        frame[15:85, 260:520] = 240
        frame[200:520, 300:980, 1] = 210
    return frame


def test_delta_hash_zero_work_gate_and_dirty_tile_speed() -> None:
    obs = LiveScreenObserver()
    obs.reset_gate_state()
    state_store.update_live_scene(None)

    frame_a = _make_textured_frame(11, header_bar=False)
    frame_a_copy = frame_a.copy()
    frame_b = _make_textured_frame(99, header_bar=True)

    fg_steam = {"hwnd": 7001, "exe": "steam.exe", "title": "Steam", "rect": (0, 0, 1280, 720)}
    uia_items = [
        {"rect": (120, 24, 90, 34), "name": "STORE", "control_type": 50019, "automation_id": "nav_store"},
        {"rect": (300, 30, 96, 36), "name": "LIBRARY", "control_type": 50019, "automation_id": "nav_lib"},
    ]

    with (
        patch.object(win_uia, "get_tree_elements", return_value=uia_items) as m_uia,
        patch.object(vision_som, "run_ocr", return_value=[{"rect": (80, 10, 90, 28), "name": "COMMUNITY", "confidence": 0.96}]) as m_ocr,
        patch.object(model_arbitrator, "generate", side_effect=AssertionError("Cloud LLM must NEVER run in LiveScreenObserver!")),
    ):
        # First frame populates initial LiveScreenScene
        s1 = obs.process_frame(frame_a, fg_info=fg_steam, cursor_pos=(320, 44), encode_webp=False)
        assert s1.foreground_hwnd == 7001
        assert "library" in s1.label_index
        assert s1.under_cursor_element == "LIBRARY"
        scans_after_first = obs.scan_count
        uia_calls_first = m_uia.call_count
        ocr_calls_first = m_ocr.call_count

        # Second identical frame -> MUST hit Zero-Work Gate (hamming == 0, 0 OCR/UIA calls!)
        h1 = compute_dhash_64x64(frame_a)
        h2 = compute_dhash_64x64(frame_a_copy)
        assert hamming_distance(h1, h2) == 0

        s2 = obs.process_frame(frame_a_copy, fg_info=fg_steam, cursor_pos=(185, 45), encode_webp=False)
        assert obs.last_hamming_distance == 0
        assert obs.scan_count == scans_after_first
        assert obs.skipped_ticks >= 1
        assert m_uia.call_count == uia_calls_first
        assert m_ocr.call_count == ocr_calls_first
        assert s2.under_cursor_element == "STORE"

        # Changed frame -> dirty-tile OCR + UIA update completes in <50ms
        t0 = time.perf_counter_ns()
        s3 = obs.process_frame(frame_b, fg_info=fg_steam, cursor_pos=(330, 42), encode_webp=False)
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert obs.last_hamming_distance > 2
        assert obs.scan_count == scans_after_first + 1
        assert m_uia.call_count == uia_calls_first + 1
        assert m_ocr.call_count > ocr_calls_first
        assert state_store.live_screen_scene is s3
        assert dt_ms < 50.0, f"Changed-frame scan took {dt_ms:.2f}ms (budget <50ms)"

    state_store.update_live_scene(None)


def test_zero_wait_preindexed_click_and_open_steam_library() -> None:
    tmp_db = Path(tempfile.mkdtemp()) / "spatial_test.db"
    scache = UISpatialCache(db_path=tmp_db, max_entries=128)
    try:
        scene = LiveScreenScene(
            timestamp=time.time(),
            foreground_hwnd=8801,
            foreground_exe="steam.exe",
            window_title="Steam",
            window_rect=(0, 0, 1920, 1080),
            elements={
                1: SoMMark(1, (80, 32, 90, 30), (125, 47), "STORE", "uia", 1.0, "TabItem"),
                2: SoMMark(2, (295, 32, 90, 32), (340, 48), "LIBRARY", "uia", 1.0, "TabItem"),
            },
            label_index={"store": (125, 47), "library": (340, 48)},
            under_cursor_element=None,
            visible_text_summary="STORE | LIBRARY",
            raw_webp_bytes=b"",
        )
        state_store.update_live_scene(scene)

        # 1. Sub-1.0ms RAM resolution + ballistic click
        clicks = []
        with patch.object(win32_input, "ballistic_move_and_click", side_effect=lambda x, y, **kw: (clicks.append((x, y)), True)[1]):
            t0 = time.perf_counter_ns()
            res = vision_som.click_live_target("LIBRARY")
            total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            assert res["success"] is True
            assert res["source"] == "live_scene_cache"
            assert res["coords"] == (340, 48)
            assert res["lookup_ms"] < 1.0
            assert clicks == [(340, 48)]
            # Verify window-relative spatial cache recorded exact offset
            resolved_spatial = ui_spatial_cache.resolve("steam.exe", "library", (0, 0, 1920, 1080))
            assert resolved_spatial is not None and resolved_spatial[:2] == (340, 48)

        # Verify SpatialCache standalone persistence (9-slice top-left anchor)
        scache.record("steam.exe", "LIBRARY", 340, 48, (0, 0, 1920, 1080))
        scaled = scache.resolve("steam.exe", "library", (100, 100, 1060, 640))
        assert scaled is not None
        assert scaled[:2] == (440, 148)

        # 2. End-to-end "Open Steam and open Library in it" (launches Steam, waits for live LIBRARY appearance, clicks)
        state_store.update_live_scene(None)
        live_screen_observer.reset_gate_state()

        def _delayed_steam_scene() -> None:
            time.sleep(0.06)
            state_store.update_live_scene(
                LiveScreenScene(
                    timestamp=time.time(),
                    foreground_hwnd=8802,
                    foreground_exe="steam.exe",
                    window_title="Steam",
                    window_rect=(0, 0, 1920, 1080),
                    elements={4: SoMMark(4, (295, 32, 90, 32), (340, 48), "LIBRARY", "uia", 1.0, "TabItem")},
                    label_index={"library": (340, 48)},
                    under_cursor_element=None,
                    visible_text_summary="STORE | LIBRARY | COMMUNITY",
                )
            )
            with live_screen_observer._scene_cv:
                live_screen_observer._scene_cv.notify_all()

        events = []
        state_machine.transition_to(AgentState.STANDBY, reason="v10 steam test")
        semantic_cache.clear()
        with (
            patch.object(app_indexer, "launch_or_focus", side_effect=lambda app: (events.append(f"launch:{app}"), threading.Thread(target=_delayed_steam_scene, daemon=True).start(), {"success": True, "foreground_exe": "steam.exe", "message": f"Launched {app}"})[2]),
            patch.object(win32_input, "ballistic_move_and_click", side_effect=lambda x, y, **kw: (events.append(("click", x, y)), True)[1]),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            res_e2e = omni_orchestrator.execute_directive("Open Steam and open Library in it", origin_source="voice_stt")
        assert res_e2e.success is True
        assert events[0] == "launch:steam"
        assert ("click", 340, 48) in events
    finally:
        scache.close()
        state_store.update_live_scene(None)


def test_youtube_settings_closed_loop_and_keyboard_write() -> None:
    scene_yt_home = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=9101,
        foreground_exe="chrome.exe",
        window_title="YouTube - Google Chrome",
        window_rect=(0, 0, 1920, 1080),
        elements={
            1: SoMMark(1, (1760, 80, 90, 36), (1805, 98), "Settings", "MenuItem", 1.0, "MenuItem"),
            2: SoMMark(2, (540, 65, 500, 40), (790, 85), "Search", "Edit", 1.0, "Edit"),
        },
        label_index={"settings": (1805, 98), "search": (790, 85)},
        visible_text_summary="YouTube | Search | Settings",
        raw_webp_bytes=b"RIFFwebp_yt_settings",
    )
    scene_yt_settings = LiveScreenScene(
        timestamp=time.time() + 1.0,
        foreground_hwnd=9101,
        foreground_exe="chrome.exe",
        window_title="Account Settings - YouTube",
        window_rect=(0, 0, 1920, 1080),
        elements={
            5: SoMMark(5, (600, 310, 360, 42), (780, 331), "Email ID", "Edit", 1.0, "Edit"),
            6: SoMMark(6, (880, 390, 110, 38), (935, 409), "Save", "Button", 1.0, "Button"),
        },
        label_index={"email id": (780, 331), "save": (935, 409)},
        visible_text_summary="Account Settings | Email ID | Save",
        raw_webp_bytes=b"RIFFwebp_yt_email",
    )

    state_store.update_live_scene(scene_yt_home)
    call_seq = []
    sendinput_ops = []

    def _mock_click(x: int, y: int, **kw) -> bool:
        call_seq.append(("ballistic_click", x, y))
        # Simulates screen transitioning to YouTube settings page right after clicking Settings!
        if (x, y) == (1805, 98):
            state_store.update_live_scene(scene_yt_settings)
            with live_screen_observer._scene_cv:
                live_screen_observer._scene_cv.notify_all()
        return True

    with (
        patch.object(win32_input, "ballistic_move_and_click", side_effect=_mock_click),
        patch.object(win32_input, "send_hotkey", side_effect=lambda keys: (sendinput_ops.append(("hotkey", list(keys))), True)[1]),
        patch.object(win32_input, "send_unicode_text", side_effect=lambda txt: (sendinput_ops.append(("text", txt)), True)[1]),
    ):
        res = gui_agent_loop.run_task(
            "Open settings in YouTube and change the email ID to ishu@test.com",
            max_steps=4,
            allow_vision_llm=False,
        )

    assert res["success"] is True
    assert call_seq == [("ballistic_click", 1805, 98), ("ballistic_click", 780, 331)]
    assert ("hotkey", ["ctrl", "a"]) in sendinput_ops
    assert ("hotkey", ["backspace"]) in sendinput_ops
    assert ("text", "ishu@test.com") in sendinput_ops
    assert ("hotkey", ["enter"]) in sendinput_ops
    state_store.update_live_scene(None)


def test_live_screen_qa_cursor_context_token_budget_and_ui_toggle() -> None:
    # 1. Verify strict <=120-token budget & <=20-element cap even with 35 controls
    many_elements = {
        i: SoMMark(i, (10 * i, 20, 80, 28), (10 * i + 40, 34), f"Game Item Number {i} Extra Long Label", "Button", 1.0, "Button")
        for i in range(1, 36)
    }
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=4242,
        foreground_exe="steam.exe",
        window_title="Steam Library - Cyberpunk 2077",
        window_rect=(0, 0, 1920, 1080),
        elements=many_elements,
        label_index={f"game item number {i} extra long label": (10 * i + 40, 34) for i in range(1, 36)},
        under_cursor_element="Play Cyberpunk",
        visible_text_summary="Cyberpunk 2077 | Elden Ring | Valorant | Steam Library",
        raw_webp_bytes=b"FAKE_WEBP_BYTES",
    )
    scene.elements[36] = SoMMark(36, (500, 400, 140, 44), (570, 422), "Play Cyberpunk", "Button", 1.0, "Button")
    scene.label_index["play cyberpunk"] = (570, 422)
    state_store.update_live_scene(scene)

    snippet = live_screen_observer.format_context_snippet(max_elements=20, max_chars=440)
    assert len(snippet) <= 480
    assert (len(snippet) / 4.0) <= 120.0, f"Exceeded 120 token cap: ~{len(snippet)/4.0:.1f} tokens"
    assert snippet.count(':"') <= 20
    assert "Under Cursor: Play Cyberpunk" in snippet
    assert (len(_TOKEN_DIET_SYS_PROMPT.format(persona_name="Ultron")) / 4.0) < 220.0

    # 2. Verify OmegaCortex injects <live_screen_vision> without attaching raw_webp_bytes on normal text Q&A
    captured = []

    def fake_llm(prompt: str, **kwargs):
        captured.append((prompt, kwargs.get("image_bytes")))
        return BrainResponse(
            text=json.dumps({
                "internal_reasoning": "Answering screen question from live_screen_vision.",
                "detected_emotion": "curious",
                "interaction_mode": "chat_only",
                "spoken_response": "You're looking at Steam Library with Cyberpunk 2077 ready to play, Ishu.",
                "dag_nodes": [],
                "cacheable_action": False,
                "memory_facts_to_save": [],
            }),
            provider="groq",
            model="qwen",
            key_slot="groq_1",
            latency_ms=85.0,
        )

    for p_mode in ("ultron", "anime_girl"):
        persona.set_persona(p_mode)
        captured.clear()
        with patch.object(model_arbitrator, "generate", side_effect=fake_llm):
            ans = omega_cortex.think("What is on my screen right now?", allow_llm=True, use_cache=False)
        assert ans.interaction_mode.value == "chat_only"
        assert "Cyberpunk" in ans.spoken_response
        assert len(captured) == 1
        assert "<live_screen_vision>" in captured[0][0]
        assert captured[0][1] is None  # Strictly NO image_bytes uploaded on normal text-resolvable Q&A!

        # Offline cursor click ("Click what my mouse is pointing at") uses under_cursor_element accurately
        clicks = []
        state_machine.transition_to(AgentState.STANDBY, reason="cursor click test")
        semantic_cache.clear()
        with (
            patch.object(win32_input, "ballistic_move_and_click", side_effect=lambda x, y, **kw: (clicks.append((x, y)), True)[1]),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            r_cur = omni_orchestrator.execute_directive("Click what my mouse is pointing at", origin_source="voice_stt")
        assert r_cur.success is True
        assert clicks == [(570, 422)]

    # 3. Verify UI Live Vision Indicator & Toggle on both Ultron & Ai views + voice toggle
    from PySide6.QtWidgets import QApplication
    from desktop_app import UltronDesktopApp
    from main import UltronSupervisor

    app = QApplication.instance() or QApplication([])
    sup = UltronSupervisor()
    win = UltronDesktopApp(sup)
    try:
        assert hasattr(win.ultron_view, "btn_live_vision")
        assert hasattr(win.ai_view, "btn_live_vision")
        with patch.object(live_screen_observer, "toggle", side_effect=[True, False]):
            win._toggle_live_screen_vision()
            assert "ON [Seeing: steam | 36 UI nodes]" in win.ultron_view.btn_live_vision.text()
            assert "ON [Seeing: steam | 36 UI nodes]" in win.ai_view.btn_live_vision.text()
            win._toggle_live_screen_vision()
            assert "OFF" in win.ultron_view.btn_live_vision.text()
            assert "OFF" in win.ai_view.btn_live_vision.text()

        # Voice toggles
        with (
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
            patch.object(live_screen_observer, "enable", return_value=True) as m_en,
            patch.object(live_screen_observer, "disable", return_value=False) as m_dis,
        ):
            r_on = omni_orchestrator.execute_directive("enable live screen vision", origin_source="voice_stt")
            r_off = omni_orchestrator.execute_directive("disable live screen vision", origin_source="voice_stt")
            assert r_on.success is True and m_en.called
            assert r_off.success is True and m_dis.called
    finally:
        persona.set_persona("ultron")
        win.close()
        state_store.update_live_scene(None)


def test_fullscreen_game_1hz_throttle_and_sommark_compatibility() -> None:
    obs = LiveScreenObserver()
    with (
        patch.object(win32_input, "get_screen_size", return_value=(1920, 1080)),
        patch("core.hardware_governor.hardware_governor.is_vram_filled", side_effect=[False, False, True]),
    ):
        game_fg = {"hwnd": 3001, "exe": "eldenring.exe", "title": "ELDEN RING", "rect": (0, 0, 1920, 1080)}
        desk_fg = {"hwnd": 3002, "exe": "steam.exe", "title": "Steam", "rect": (100, 100, 1400, 900)}
        assert obs._get_tick_interval_sec(game_fg) == 1.0  # Fullscreen game -> 1 Hz
        assert obs._get_tick_interval_sec(desk_fg) == 0.25  # Normal desktop -> 4 Hz
        assert obs._get_tick_interval_sec(desk_fg) == 1.0   # GPU pressure -> 1 Hz

    mark = SoMMark(7, (100, 50, 80, 30), (140, 65), "LIBRARY", "uia", 1.0, "TabItem")
    assert mark.id == 7
    assert mark.cx == 140
    assert mark.cy == 65
    assert mark.bbox == (100, 50, 80, 30)
    assert mark.control_type == "TabItem"


def test_ballistic_bezier_click_and_clear_write_hardware_sequence() -> None:
    sent_moves = []
    sent_hotkeys = []
    sent_text = []

    with (
        patch.object(win32_input, "get_cursor_pos", return_value=(100, 100)),
        patch.object(win32_input, "move_mouse_abs", side_effect=lambda x, y: (sent_moves.append((x, y)), True)[1]),
        patch.object(win32_input, "click_at", side_effect=lambda x, y, **kw: (sent_moves.append(("click", x, y)), True)[1]),
        patch.object(win32_input, "send_hotkey", side_effect=lambda k: (sent_hotkeys.append(list(k)), True)[1]),
        patch.object(win32_input, "send_unicode_text", side_effect=lambda t: (sent_text.append(t), True)[1]),
    ):
        ok = win32_input.click_clear_and_write(800, 450, "Cyberpunk", clear_first=True, submit_key="enter", duration_ms=25)
    assert ok is True
    assert len(sent_moves) >= 4
    assert ("click", 800, 450) in sent_moves
    assert sent_hotkeys == [["ctrl", "a"], ["backspace"], ["enter"]]
    assert sent_text == ["Cyberpunk"]


def test_zero_sentence_stripping_with_live_screen_vision() -> None:
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=5001,
        foreground_exe="steam.exe",
        window_title="Steam",
        elements={1: SoMMark(1, (295, 32, 90, 32), (340, 48), "LIBRARY", "uia", 1.0, "TabItem")},
        label_index={"library": (340, 48)},
    )
    state_store.update_live_scene(scene)
    prompts_seen = []

    def fake_llm(prompt: str, **kwargs):
        prompts_seen.append(prompt)
        return BrainResponse(
            text=json.dumps({
                "internal_reasoning": "User politely asked to open LIBRARY visible on screen.",
                "detected_emotion": "neutral",
                "interaction_mode": "action_only",
                "spoken_response": "Opening your Steam Library, Ishu.",
                "dag_nodes": [{"step_id": 1, "tool_name": "screen_click_target", "args": {"target_text": "LIBRARY", "x": 340, "y": 48}, "depends_on": []}],
                "cacheable_action": True,
                "memory_facts_to_save": [],
            }),
            provider="groq",
            model="qwen",
            key_slot="groq_1",
            latency_ms=45.0,
        )

    try:
        full_sentence = "Can you please open Library?"
        with patch.object(model_arbitrator, "generate", side_effect=fake_llm):
            res = omega_cortex.think(full_sentence, allow_llm=True, use_cache=False, allow_reflex=True)
        assert len(prompts_seen) == 1
        assert f"User: {full_sentence}" in prompts_seen[0]
        assert "<live_screen_vision>" in prompts_seen[0]
        assert res.dag_nodes and res.dag_nodes[0].tool_name == "screen_click_target"
    finally:
        state_store.update_live_scene(None)


def test_gui_agent_loop_vision_vlm_fallback_with_cached_webp() -> None:
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=6101,
        foreground_exe="msedge.exe",
        window_title="Account Settings",
        window_rect=(0, 0, 1920, 1080),
        elements={10: SoMMark(10, (700, 300, 260, 40), (830, 320), "Profile Input", "Edit", 1.0, "Edit")},
        label_index={"profile input": (830, 320)},
        raw_webp_bytes=b"FAKE_CACHED_WEBP_BYTES",
    )
    state_store.update_live_scene(scene)
    vision_calls = []
    clicks = []
    typed = []

    def fake_vlm(prompt: str, **kwargs):
        vision_calls.append(kwargs.get("image_bytes"))
        return BrainResponse(
            text=json.dumps({
                "done": True,
                "action": "click_and_write",
                "target_label": "Profile Input",
                "mark_id": 10,
                "x": 830,
                "y": 320,
                "text": "ishu@test.com",
                "clear_first": True,
                "submit_key": "enter",
                "reason": "Updated email field.",
            }),
            provider="google",
            model="gemini-3.5-flash",
            key_slot="google_1",
            latency_ms=110.0,
        )

    try:
        with (
            patch.object(model_arbitrator, "generate", side_effect=fake_vlm),
            patch.object(win32_input, "ballistic_move_and_click", side_effect=lambda x, y, **kw: (clicks.append((x, y)), True)[1]),
            patch.object(win32_input, "send_hotkey", return_value=True),
            patch.object(win32_input, "send_unicode_text", side_effect=lambda txt: (typed.append(txt), True)[1]),
        ):
            res = gui_agent_loop.run_task("update my account handle", max_steps=2, allow_vision_llm=True)
        assert res["success"] is True
        assert vision_calls == [b"FAKE_CACHED_WEBP_BYTES"]
        assert clicks == [(830, 320)]
        assert typed == ["ishu@test.com"]
    finally:
        state_store.update_live_scene(None)


def test_live_screen_qa_from_ram_avoids_disk_capture_and_respects_privacy() -> None:
    scene_ok = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=7777,
        foreground_exe="steam.exe",
        window_title="Steam",
        elements={1: SoMMark(1, (100, 100, 120, 40), (160, 120), "Cyberpunk 2077", "Button", 1.0, "Button")},
        label_index={"cyberpunk 2077": (160, 120)},
        visible_text_summary="Cyberpunk 2077 | Elden Ring",
    )
    state_store.update_live_scene(scene_ok)
    try:
        with (
            patch("control.win32_kernel.win32_kernel.get_foreground_window_info", return_value={"hwnd": 7777, "title": "Steam"}),
            patch("vision.screen_grabber.screen_grabber.capture_screen_to_disk", side_effect=AssertionError("Must not capture disk when LiveScreenScene is fresh!")),
            patch.object(model_arbitrator, "generate", return_value=BrainResponse("Cyberpunk 2077 and Elden Ring are visible, Ishu.", "groq", "qwen", "groq_1", 90.0)),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            r = omni_orchestrator.execute_directive("Which games are visible on my screen?", origin_source="voice_stt")
        assert r.success is True
        assert "Cyberpunk" in r.message

        # Privacy gate still blocks sensitive windows even when live_screen_scene is populated
        with (
            patch("control.win32_kernel.win32_kernel.get_foreground_window_info", return_value={"hwnd": 7777, "title": "PayPal - Sign In"}),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            r_priv = omni_orchestrator.execute_directive("What is on my screen right now?", origin_source="voice_stt")
        assert r_priv.success is False
        assert r_priv.error == "PRIVACY_REDACTED"
    finally:
        state_store.update_live_scene(None)


def test_hud_windows_render_with_live_vision_state() -> None:
    from PySide6.QtWidgets import QApplication
    from ui.hud_window import CyberpunkTacticalHUD
    from ui.tactical_hud import TacticalHUD

    app = QApplication.instance() or QApplication([])
    state_store.update_desktop(live_vision_enabled=True, last_som_count=12, foreground_exe="chrome.exe")
    c_hud = CyberpunkTacticalHUD()
    t_hud = TacticalHUD()
    try:
        c_hud.repaint()
        t_hud.repaint()
        assert state_store.snapshot().desktop.live_vision_enabled is True
    finally:
        c_hud.close()
        t_hud.close()
        state_store.update_desktop(live_vision_enabled=False, last_som_count=0)


def test_hardware_governor_fast_ollama_port_skip_and_camera_idle() -> None:
    from core.hardware_governor import hardware_governor
    from vision.dual_camera_manager import dual_camera_manager

    # When Ollama port is closed, unload_idle_ollama_models must return in <100ms with 0 HTTP blocks
    t0 = time.perf_counter_ns()
    with patch.object(hardware_governor, "_is_ollama_port_open", return_value=False):
        hardware_governor.unload_idle_ollama_models()
    dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert dt_ms < 50.0
    assert isinstance(dual_camera_manager.is_streaming, bool)


def test_groq_json_validate_recovery_and_model_router_live_vision_prompt() -> None:
    from types import SimpleNamespace
    from agent.model_router import model_router
    from brain.key_pool_manager import KeySlot

    # 1. Groq json_validate_failed auto-retry without strict response_format gate
    calls = []

    class _FakeGroqCompletions:
        def create(self, **kwargs):
            calls.append(kwargs.copy())
            if "response_format" in kwargs:
                raise RuntimeError("Error code: 400 - {'error': {'code': 'json_validate_failed'}}")
            msg = SimpleNamespace(content='{"ok": true, "answer": "recovered"}')
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeGroqCompletions()))
    slot = KeySlot(provider="groq", slot_id="groq_test", api_key="gsk_test")
    with patch.object(model_arbitrator, "_get_groq_client", return_value=fake_client):
        out = model_arbitrator._call_groq(slot, "hi", "sys", json_mode=True, max_tokens=300)
    assert '"ok": true' in out
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]

    # 2. ModelRouter injects <live_screen_vision> into enriched system prompt when scene is fresh
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=8181,
        foreground_exe="code.exe",
        window_title="main.py - VS Code",
        elements={1: SoMMark(1, (20, 20, 90, 28), (65, 34), "Run Tests", "Button", 1.0, "Button")},
        label_index={"run tests": (65, 34)},
    )
    state_store.update_live_scene(scene)
    try:
        sys_prompt = model_router._build_enriched_system_prompt(is_anime=False)
        assert "<live_screen_vision>" in sys_prompt
        assert "code.exe" in sys_prompt
    finally:
        state_store.update_live_scene(None)


