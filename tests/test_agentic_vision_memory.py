"""
Verification suite for:
1. Persistent JSONL file-backed chat memory & search recall (`agent/in_ram_cortex.py`)
2. Advanced closed-loop Vision + Mouse + Keyboard agent (`automation/gui_agent_loop.py`)
   - WhatsApp multi-step click -> search contact -> type message
   - Vision VLM move / drag / double_click / type_text actions (YouTube video & Blender 3D modeling)
3. Auto-Vision activation when minimized to corner Mini-Orb (`desktop_app.py`)
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from agent.in_ram_cortex import InRamNeuralCortex
from automation.gui_agent_loop import GUIActionLoop
from automation.live_screen_observer import LiveScreenScene
from automation.vision_som import SoMMark


def test_persistent_file_chat_memory_and_search() -> None:
    """Chat turns persist to JSONL file, reload cleanly, and support keyword recall."""
    with tempfile.TemporaryDirectory() as tmp:
        hist_file = Path(tmp) / "chat_history.jsonl"
        cortex = InRamNeuralCortex()
        cortex.record_interaction("USER", "Remind me about my Blender 3D spaceship project.", persist_file=hist_file)
        cortex.record_interaction("CORE", "Got it, Ishu! I'll remember your Blender 3D spaceship project.", persist_file=hist_file)
        cortex.record_interaction("USER", "Send a message to Mom later.", persist_file=hist_file)

        assert hist_file.exists()
        lines = [ln for ln in hist_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 3

        # Clear in-memory history and reload from JSONL file
        with cortex._cache_lock:
            cortex._conversation_history.clear()
        cortex._load_persisted_dialogue(history_file=hist_file)

        recent = cortex.get_recent_context(count=8)
        assert "Blender 3D spaceship" in recent
        assert "Send a message to Mom later." in recent

        recalled = cortex.search_chat_history("spaceship", limit=2)
        assert "spaceship" in recalled.lower()


def test_whatsapp_multi_step_cursor_and_typing_workflow() -> None:
    """GUIActionLoop decomposes and executes WhatsApp open -> search 'mom' -> type 'ishu beta'."""
    loop = GUIActionLoop()
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=101,
        foreground_exe="explorer.exe",
        window_title="Desktop",
        window_rect=(0, 0, 1920, 1080),
        elements={
            1: SoMMark(1, (100, 100, 60, 60), (130, 130), "WhatsApp", "uia", 1.0, "Button"),
            2: SoMMark(2, (200, 120, 220, 32), (310, 136), "Search", "uia", 1.0, "Edit"),
            3: SoMMark(3, (600, 960, 500, 40), (850, 980), "Type a message", "uia", 1.0, "Edit"),
        },
        label_index={"whatsapp": (130, 130), "search": (310, 136), "type a message": (850, 980)},
        raw_webp_bytes=b"fake_webp",
    )

    clicks = []
    typed = []

    with patch("automation.gui_agent_loop.live_screen_observer.get_or_capture_scene", return_value=scene), patch(
        "automation.gui_agent_loop.live_screen_observer.wait_for_scene_change", return_value=True
    ), patch(
        "automation.gui_agent_loop.win32_input.ballistic_move_and_click",
        side_effect=lambda x, y, **kw: clicks.append((x, y)) or True,
    ), patch(
        "automation.gui_agent_loop.win32_input.click_clear_and_write",
        side_effect=lambda x, y, txt, **kw: typed.append((x, y, txt)) or True,
    ):
        res = loop.run_task(
            "move the cursor and open whatsapp on my screen and then type message ishu beta to mom",
            allow_vision_llm=False,
        )

    assert res["success"] is True
    assert (130, 130) in clicks
    assert (310, 136, "mom") in typed
    assert (850, 980, "ishu beta") in typed


def test_vision_vlm_move_drag_and_blender_or_youtube() -> None:
    """GUIActionLoop actuates Vision VLM move, drag, and click steps for 3D modeling or YouTube."""
    loop = GUIActionLoop()
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=202,
        foreground_exe="blender.exe",
        window_title="Blender",
        window_rect=(0, 0, 1920, 1080),
        elements={
            1: SoMMark(1, (400, 300, 300, 180), (550, 390), "3D Viewport", "uia", 1.0, "Pane"),
        },
        label_index={"3d viewport": (550, 390)},
        raw_webp_bytes=b"fake_webp",
    )

    vlm_steps = iter([
        json.dumps({"done": False, "action": "move", "x": 550, "y": 390, "reason": "Hover viewport"}),
        json.dumps({"done": True, "action": "drag", "x": 550, "y": 390, "to_x": 700, "to_y": 450, "reason": "Extrude mesh"}),
    ])

    moves = []
    drags = []

    with patch("automation.gui_agent_loop.live_screen_observer.get_or_capture_scene", return_value=scene), patch(
        "automation.gui_agent_loop.live_screen_observer.wait_for_scene_change", return_value=True
    ), patch("automation.gui_agent_loop.model_arbitrator.generate") as mock_gen, patch(
        "automation.gui_agent_loop.win32_input.ballistic_move",
        side_effect=lambda x, y, **kw: moves.append((x, y)) or True,
    ), patch(
        "automation.gui_agent_loop.win32_input.drag_and_drop",
        side_effect=lambda x1, y1, x2, y2, **kw: drags.append((x1, y1, x2, y2)) or True,
    ):
        mock_gen.side_effect = lambda *a, **kw: type("R", (), {"provider": "google", "text": next(vlm_steps)})()
        res = loop.run_task("make a 3d model with mouse and keyboard", max_steps=4, allow_vision_llm=True)

    assert res["success"] is True
    assert (550, 390) in moves
    assert (550, 390, 700, 450) in drags


def test_corner_minimize_auto_activates_live_vision() -> None:
    """Entering Mini-Orb corner mode automatically starts live_screen_vision and live_screen_observer."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from main import UltronSupervisor
    import desktop_app

    app = QApplication.instance() or QApplication([])
    _ = app
    win = desktop_app.UltronDesktopApp(UltronSupervisor())
    try:
        with patch.object(desktop_app.live_screen_vision, "start") as mock_lsv_start, patch(
            "automation.live_screen_observer.live_screen_observer.start"
        ) as mock_lso_start:
            win.enter_mini_orb_mode()
            assert win.is_mini_orb_mode is True
            mock_lsv_start.assert_called_once_with(mini_orb_mode=True)
            mock_lso_start.assert_called_once()
    finally:
        win.restore_from_mini_orb_mode()
        win.close()


def test_win32_virtual_desk_fitts_jerk_and_scancodes() -> None:
    """Verifies Virtual Desktop mapping, Fitts+Minimum-Jerk ballistic move snap, and wVk+wScan keys."""
    from automation.win32_input import Win32InputInjector

    inj = Win32InputInjector()
    with patch.object(inj, "get_virtual_screen_rect", return_value=(-1920, 0, 3840, 1080)):
        ax, ay = inj._to_virtual_abs(0, 540)
        assert 32700 <= ax <= 32850
        assert 32700 <= ay <= 32850

    ki_inp = inj.build_key_input("c", key_up=False)
    assert ki_inp.union.ki.wVk == ord("C")
    assert ki_inp.union.ki.wScan > 0

    snaps = []
    with patch.object(inj, "get_cursor_pos", return_value=(100, 100)), patch.object(
        inj, "move_mouse_abs", side_effect=lambda x, y: snaps.append((x, y)) or True
    ), patch.object(
        inj, "_send_mouse_abs", side_effect=lambda x, y: snaps.append(("SNAP", x, y)) or True
    ):
        ok = inj.ballistic_move(600, 350, duration_ms=25, target_w=40)
    assert ok is True
    assert snaps[-1] == ("SNAP", 600, 350)


def test_9slice_spatial_cache_and_uia_invalidation() -> None:
    """9-slice corner anchor preserves top-right offsets across resize & invalidates on UIA mismatch."""
    from automation.ui_spatial_cache import UISpatialCache

    with tempfile.TemporaryDirectory() as tmp:
        uc = UISpatialCache(db_path=Path(tmp) / "uc_9slice.db")
        # Top-right close/settings button 70px from right edge, 30px from top edge
        uc.record("msedge.exe", "Close", 1850, 30, (0, 0, 1920, 1080))
        pt_resized = uc.resolve("msedge.exe", "Close", (0, 0, 1280, 720))
        assert pt_resized == (1210, 30, "close")

        # UIA mismatch invalidates stale cache entry immediately
        with patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Unrelated Banner", "enabled": True}):
            stale = uc.resolve("msedge.exe", "Close", (0, 0, 1280, 720), verify_uia=True)
            assert stale is None
        assert uc.resolve("msedge.exe", "Close", (0, 0, 1280, 720)) is None
        uc.close()


def test_som_filtering_csv_legend_and_short_json_vlm() -> None:
    """Verifies giant-root/tiny box filtering, SoM WebP badges, CSV legend, and short VLM JSON mapping."""
    import numpy as np
    from automation.live_screen_observer import LiveScreenObserver
    from automation.vision_som import VisionSoMEngine, nms_fuse_boxes

    marks = nms_fuse_boxes(
        uia_boxes=[
            {"rect": (0, 0, 1900, 1060), "name": "RootPane", "control_type": "Pane"},  # >85% giant root -> drop
            {"rect": (10, 10, 4, 4), "name": "TinyDot", "control_type": "Text"},      # <8px noise -> drop
            {"rect": (300, 200, 120, 36), "name": "Send Button With Very Long Description Over 40 Chars", "control_type": 50000},
        ],
        ocr_boxes=[],
        screen_size=(1920, 1080),
    )
    assert len(marks) == 1
    assert marks[0].control_type == "Button"

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    webp = VisionSoMEngine.render_som_annotated_webp(frame, {14: SoMMark(14, (300, 200, 120, 36), (360, 218), "Send", "uia", 1.0, "Button")})
    assert len(webp) > 20

    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=909,
        foreground_exe="whatsapp.exe",
        window_title="WhatsApp",
        elements={
            14: SoMMark(14, (300, 200, 120, 36), (360, 218), "Send Button With Very Long Description Over 40 Chars", "uia", 1.0, "Button"),
            5: SoMMark(5, (500, 900, 400, 40), (700, 920), "Message Box", "uia", 1.0, "Edit"),
        },
        id_to_rect={14: (360, 218, 120, 36), 5: (700, 920, 400, 40)},
        raw_webp_bytes=webp,
    )
    legend = LiveScreenObserver.format_som_csv_legend(scene, max_label_chars=40)
    assert "ID|Type|Text" in legend
    assert "(360" not in legend and "(700" not in legend  # zero raw coords
    assert "14|Button|" in legend
    for line in legend.splitlines()[1:]:
        assert len(line.split("|", 2)[2]) <= 40

    # Test short JSON actuation via GUIActionLoop
    loop = GUIActionLoop()
    clicks = []
    written = []
    vlm_replies = iter([
        json.dumps({"a": "type", "id": 5, "t": "hello"}),
        json.dumps({"a": "click", "id": 14}),
        json.dumps({"a": "done", "id": 0, "t": ""}),
    ])
    with patch("automation.gui_agent_loop.live_screen_observer.get_or_capture_scene", return_value=scene), patch(
        "automation.gui_agent_loop.live_screen_observer.wait_for_scene_change", return_value=scene
    ), patch(
        "automation.gui_agent_loop.model_arbitrator.generate",
        side_effect=lambda *a, **kw: type("R", (), {"provider": "google", "text": next(vlm_replies)})(),
    ), patch(
        "automation.gui_agent_loop.win32_input.click_clear_and_write",
        side_effect=lambda x, y, t, **kw: written.append((x, y, t)) or True,
    ), patch(
        "automation.gui_agent_loop.win32_input.ballistic_move_and_click",
        side_effect=lambda x, y, **kw: clicks.append((x, y)) or True,
    ):
        res = loop.run_task("type hello and click send", max_steps=4, allow_vision_llm=True)

    assert res["success"] is True
    assert (700, 920, "hello") in written
    assert (360, 218) in clicks

