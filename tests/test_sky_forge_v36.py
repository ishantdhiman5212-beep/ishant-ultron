"""
Project Ultron SKY-FORGE v36.0 Verification Suite (OpenSky Upgrades):
Covers:
  1. InputStabilityGuard: transient shell settling, physical key/mouse takeover, focus anchor, duplicate-click breaker
  2. Win32InputInjector: borrow-and-return pointer + Win32 GetClipboardSequenceNumber paste ownership
  3. VisionSoMEngine & SoMTargetOverlay: non-obscuring badge layout, secret redaction, 20s "Show Numbers" / "Click N"
  4. ActionFirewall & HITLAuthDialog: harmless UI exclusions, chat/terminal Enter gate, visible Unicode preview
  5. UserWorkflowEngine & ReflexRouter: parameterized {{var}} workflows, window lock, "a little more" scroll, Omni wiring
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_input_stability_guard_settle_focus_and_duplicate_click_breaker() -> None:
    from automation.input_stability_guard import FocusAnchor, InputStabilityGuard

    g = InputStabilityGuard()
    # 1. Transient shell/0 HWND settling returns real app HWND without false abort
    seq = iter([{"hwnd": 0, "exe": ""}, {"hwnd": 9001, "exe": "shellexperiencehost.exe"}, {"hwnd": 4242, "exe": "notepad.exe"}])
    with patch("automation.win32_input.win32_input.get_foreground_info", side_effect=lambda: next(seq)):
        settled = g.await_settled_foreground(expected_hwnd=4242, timeout_ms=250)
    assert settled == 4242

    # 2. Focus anchor detects mid-action window change cleanly
    anchor = FocusAnchor(hwnd=4242, exe="notepad.exe", frame_rect=(0, 0, 800, 600))
    with patch.object(g, "await_settled_foreground", return_value=7777):
        ok, msg = g.verify_focus_anchor_intact(anchor)
        assert ok is False and "changed" in msg

    # 3. Duplicate-click circuit breaker blocks repeat click when patch is unchanged, allows when changed
    g.record_post_click_effect("left_click", 500, 300, hwnd=4242, before_digest="abc123", after_digest="abc123")
    allowed_same, reason = g.check_repeat_click_allowed("left_click", 502, 301, hwnd=4242, patch_digest="abc123")
    assert allowed_same is False and "did not respond" in reason

    allowed_changed, _ = g.check_repeat_click_allowed("left_click", 502, 301, hwnd=4242, patch_digest="def999")
    assert allowed_changed is True


def test_win32_pointer_borrow_and_clipboard_sequence_ownership() -> None:
    from automation.win32_input import Win32InputInjector
    from automation.input_stability_guard import input_stability_guard

    inj = Win32InputInjector()
    moves = []
    # Borrow pointer moves to target, clicks, and returns physical cursor to home=(120, 240)
    with patch.object(input_stability_guard, "is_mouse_button_pressed", return_value=False), \
         patch.object(input_stability_guard, "capture_local_patch_digest", side_effect=["p1", "p2"]), \
         patch.object(input_stability_guard, "check_repeat_click_allowed", return_value=(True, "ok")), \
         patch.object(inj, "get_foreground_info", return_value={"hwnd": 1111}), \
         patch.object(inj, "get_cursor_pos", side_effect=[(120, 240), (800, 500)]), \
         patch.object(inj, "ballistic_move_and_click", return_value=True) as m_click, \
         patch.object(inj, "_send_mouse_abs", side_effect=lambda x, y: moves.append((x, y)) or True):
        ok = inj.borrow_pointer_and_click(800, 500)
    assert ok is True
    m_click.assert_called_once()
    assert moves[-1] == (120, 240)

    # Borrow aborts if user keeps mouse button pressed
    with patch.object(input_stability_guard, "is_mouse_button_pressed", return_value=True), \
         patch("time.sleep"):
        assert inj.borrow_pointer_and_click(800, 500) is False

    # Clipboard sequence mismatch before paste aborts and never clobbers newer user copy
    clips = ["original"]
    seqs = iter([10, 11, 12, 12])  # seq_before=10, seq_after_set=11, external copy bumped to 12!

    def _set(val: str) -> bool:
        clips[0] = val
        return True

    with patch.object(inj, "get_clipboard_text", side_effect=lambda: clips[0]), \
         patch.object(inj, "set_clipboard_text", side_effect=_set), \
         patch.object(inj, "get_clipboard_sequence_number", side_effect=lambda: next(seqs)), \
         patch.object(inj, "send_hotkey") as m_hk:
        ok_paste = inj.paste_text_preserve_clipboard("Ultron text", restore_delay_s=0.01)
    assert ok_paste is False
    m_hk.assert_not_called()
    assert clips[0] == "Ultron text"  # did NOT restore over newer copy!


def test_non_obscuring_som_badges_sanitization_and_overlay_paint() -> None:
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from automation.vision_som import (
        SoMMark,
        compute_non_obscuring_badge_positions,
        sanitize_control_label,
    )
    from ui.som_overlay import SoMTargetOverlay

    assert sanitize_control_label("Submit Form") == "Submit Form"
    assert sanitize_control_label("sk-proj-secret12345") == ""
    assert sanitize_control_label("OTP: 918273") == ""

    marks = [
        SoMMark(1, (200, 200, 100, 32), (250, 216), "Save", "uia", 1.0, "Button"),
        SoMMark(2, (320, 200, 100, 32), (370, 216), "Cancel", "uia", 1.0, "Button"),
        SoMMark(3, (200, 260, 120, 32), (260, 276), "Export", "uia", 1.0, "Button"),
    ]
    pos = compute_non_obscuring_badge_positions(marks, screen_size=(1920, 1080))
    assert set(pos.keys()) == {1, 2, 3}
    # Badge 1 must sit cleanly OUTSIDE rect (200..300, 200..232) and badges must not overlap
    bx1, by1 = pos[1]
    assert bx1 < 200 or bx1 > 300 or by1 < 200 or by1 > 232
    pts = list(pos.values())
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            assert abs(pts[i][0] - pts[j][0]) >= 33 or abs(pts[i][1] - pts[j][1]) >= 32

    app = QApplication.instance() or QApplication([])
    assert app is not None
    ov = SoMTargetOverlay()
    try:
        ov.set_marks(
            [{"id": m.mark_id, "rect": m.rect, "label": m.label, "badge_pos": pos[m.mark_id]} for m in marks],
            ttl_ms=20000,
        )
        img = QImage(500, 400, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(0)
        ov.render(img)
        arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((400, 500, 4))
        assert int(arr[:, :, 3].max()) > 0
    finally:
        ov.close()


def test_parse_number_command_and_interactive_show_click_hide() -> None:
    from automation.vision_som import SoMMark, VisionSoMEngine, parse_number_command

    assert parse_number_command("Show the numbers.") == {"action": "show"}
    assert parse_number_command("hide numbers") == {"action": "hide"}
    assert parse_number_command("click number fourteen", numbers_active=True) == {
        "action": "click",
        "num": 14,
        "double": False,
        "button": "left",
    }
    assert parse_number_command("double click 7", numbers_active=True) == {
        "action": "click",
        "num": 7,
        "double": True,
        "button": "left",
    }
    assert parse_number_command("right click 3", numbers_active=True) == {
        "action": "click",
        "num": 3,
        "double": False,
        "button": "right",
    }
    assert parse_number_command("click 99", numbers_active=True) == {"action": "invalid", "raw": "99"}

    som = VisionSoMEngine()
    fake_marks = [
        SoMMark(1, (100, 120, 80, 30), (140, 135), "Compose", "uia", 1.0, "Button"),
        SoMMark(2, (220, 120, 80, 30), (260, 135), "Refresh", "uia", 1.0, "Button"),
    ]
    with patch("automation.vision_som.win32_input.get_foreground_info", return_value={"hwnd": 5555, "exe": "msedge.exe"}), \
         patch.object(som, "ground_screen", return_value=fake_marks), \
         patch("automation.input_stability_guard.input_stability_guard.await_settled_foreground", return_value=5555), \
         patch("automation.vision_som.win32_input.borrow_pointer_and_click", return_value=True) as m_borrow:
        res_show = som.show_numbers()
        assert res_show["success"] is True and res_show["count"] == 2
        assert som.numbers_active is True

        res_click = som.click_numbered_control(2)
        assert res_click["success"] is True
        m_borrow.assert_called_once_with(260, 135, button="left", double=False, expected_hwnd=5555)
        assert som.numbers_active is False


def test_action_firewall_exclusions_chat_enter_and_visible_preview() -> None:
    from PySide6.QtWidgets import QApplication
    from security.action_firewall import ActionFirewall, RiskTier, visible_sanitized_preview
    from ui.hitl_auth_dialog import HITLAuthDialog

    # 1. Benign UI labels must NOT falsely trigger TIER_2_CRITICAL
    for benign in ("Order history", "Move up", "Posts", "Shared"):
        tier, _ = ActionFirewall.evaluate_action("screen_click", benign)
        assert tier < RiskTier.TIER_2_CRITICAL

    # 2. Pressing Enter inside chat or terminal triggers TIER_2_CRITICAL
    tier_wa, _ = ActionFirewall.evaluate_action("press_key", "enter", {"key": "enter", "foreground_exe": "WhatsApp.exe"})
    assert tier_wa == RiskTier.TIER_2_CRITICAL

    # 3. Visible sanitized preview exposes hidden control/bidi chars cleanly inside HITL dialog
    sneaky = "Send\u202e\u200bmessage\tnow\nplease"
    cleaned = visible_sanitized_preview(sneaky)
    assert "[U+202E]" in cleaned and "[U+200B]" in cleaned and "⇥" in cleaned and "↵\n" in cleaned

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = HITLAuthDialog(sneaky, "chat_submit")
    dlg.close()


def test_user_workflow_engine_save_bind_window_lock_and_orchestrator() -> None:
    from brain.os_tools import TOOL_REGISTRY
    from brain.user_workflows import UserWorkflowEngine
    from brain.reflex_router import reflex_router

    assert "numbers_overlay" in TOOL_REGISTRY
    assert "user_workflow" in TOOL_REGISTRY

    # ReflexRouter Law 2 + new shortcuts + 15s "a little more" continuation
    assert reflex_router.route_atomic("zoom in").args["keys"] == ["ctrl", "="]
    assert reflex_router.route_atomic("go back").args["keys"] == ["alt", "left"]
    m_sc = reflex_router.route_atomic("scroll down")
    assert m_sc is not None and m_sc.args["clicks"] == -5
    m_more = reflex_router.route_atomic("a little more")
    assert m_more is not None and m_more.args["clicks"] == -2
    assert reflex_router.route_atomic("can you please zoom in") is None  # Law 2 intact!

    with tempfile.TemporaryDirectory() as tmp:
        wf = UserWorkflowEngine(storage_path=Path(tmp) / "wf.json")
        res = wf.save_workflow("search web", "open chrome; wait for search; type {{query}}; press enter")
        assert res["success"] is True and res["fields"] == ["query"]
        assert "search web" in wf.list_workflows()["workflows"]

        steps = wf.bind_inputs(
            wf._load_all()["search web"]["steps"],
            ["query"],
            "python asyncio",
        )
        assert steps[2] == {"action": "type", "text": "python asyncio"}

        # Aborts immediately if active window changes mid-workflow
        with patch("automation.app_indexer.app_indexer.launch_or_focus", return_value={"success": True}), \
             patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
             patch("automation.input_stability_guard.input_stability_guard.is_mouse_button_pressed", return_value=False), \
             patch("automation.win32_input.win32_input.get_foreground_info", side_effect=[{"hwnd": 100}, {"hwnd": 999}]):
            run_res = wf.run_workflow("search web", "test query")
        assert run_res["success"] is False and "active window changed" in run_res["message"]

        assert wf.delete_workflow("search web")["success"] is True

    # OmniOrchestrator fast-path handles "show numbers" -> "click fourteen" with zero LLM calls
    from agent.omni_orchestrator import omni_orchestrator
    from automation.vision_som import vision_som

    with patch.object(vision_som, "show_numbers", return_value={"success": True, "message": "Numbered 8 controls."}), \
         patch.object(vision_som, "click_numbered_control", return_value={"success": True, "message": "Clicked #14."}), \
         patch("agent.omni_orchestrator.ultron_voice.speak"):
        r1 = omni_orchestrator.execute_directive("show numbers", origin_source="voice_stt")
        assert r1.success is True and "Numbered 8 controls" in r1.message
        with patch("automation.vision_som.VisionSoMEngine.numbers_active", new=True):
            r2 = omni_orchestrator.execute_directive("click number fourteen", origin_source="voice_stt")
            assert r2.success is True and "Clicked #14" in r2.message


def test_uia_multipattern_toggle_expand_select_and_set_value() -> None:
    from unittest.mock import MagicMock
    from automation.win_uia import WindowsUIAEngine
    from brain.os_tools import execute_os_tool

    eng = WindowsUIAEngine.__new__(WindowsUIAEngine)
    eng._com_uia = None
    fake_el = MagicMock()
    patterns = {}

    def _get_pat(pid: int):
        return patterns.get(pid)

    fake_el.GetCurrentPattern.side_effect = _get_pat
    patterns[10017] = MagicMock()  # ScrollItem
    patterns[10015] = MagicMock()  # Toggle
    patterns[10005] = MagicMock()  # ExpandCollapse
    patterns[10010] = MagicMock()  # SelectionItem
    vp = MagicMock()
    vp.CurrentIsReadOnly = False
    patterns[10002] = vp           # ValuePattern

    fake_tree = [{"name": "Dark Theme", "automation_id": "chk_dark", "control_type": 50002, "rect": (10, 20, 120, 30), "uia_element": fake_el}]
    with patch.object(eng, "get_tree_elements", return_value=fake_tree):
        assert eng.click_or_type("toggle", "Dark Theme")["success"] is True
        patterns[10015].Toggle.assert_called_once()
        patterns[10017].ScrollIntoView.assert_called()

        assert eng.click_or_type("expand", "Dark Theme")["success"] is True
        patterns[10005].Expand.assert_called_once()

        assert eng.click_or_type("select", "Dark Theme")["success"] is True
        patterns[10010].Select.assert_called_once()

        assert eng.click_or_type("set_value", "Dark Theme", text="hello")["success"] is True
        vp.SetValue.assert_called_once_with("hello")

    # tool_uia_act routes toggle directly to win_uia without blind click fallback
    with patch("automation.win_uia.win_uia.click_or_type", return_value={"success": True, "message": "Toggled UIA"}) as m_ct:
        r = execute_os_tool("uia_act", {"action": "toggle", "target": "Dark Theme"})
        assert r["success"] is True
        m_ct.assert_called_once_with(action="toggle", target="Dark Theme", text="")


def test_browser_cdp_active_tab_switch_select_scroll_and_wait() -> None:
    from automation.browser_cdp import BrowserCDPController

    cdp = BrowserCDPController(cdp_port=9222)
    tabs = [
        {"id": "t1", "type": "page", "title": "GitHub", "url": "https://github.com", "webSocketDebuggerUrl": "ws://1"},
        {"id": "t2", "type": "page", "title": "OpenSky", "url": "https://opensky.local", "webSocketDebuggerUrl": "ws://2"},
    ]
    eval_calls = []

    def _fake_eval(ws: str, js: str):
        eval_calls.append((ws, js))
        if "visibilityState" in js:
            return ws == "ws://2"
        return True

    with patch.object(cdp, "is_cdp_available", return_value=True), \
         patch.object(cdp, "list_tabs", return_value=tabs), \
         patch.object(cdp, "_eval_ws", side_effect=_fake_eval):
        active = cdp._get_active_tab()
        assert active is not None and active["id"] == "t2"

        res_sc = cdp.dom_interact("scroll", target="bottom")
        assert res_sc["success"] is True and any("ws://2" == w for w, _ in eval_calls)

        res_sel = cdp.dom_interact("select", target="country", text="India")
        assert res_sel["success"] is True

        res_wait = cdp.dom_interact("wait_for", target="Submit Order", timeout_sec=0.5)
        assert res_wait["success"] is True


def test_smart_waiter_download_window_folders_and_tile_side_by_side() -> None:
    from automation.app_indexer import app_indexer
    from automation.os_controls import os_controls
    from automation.smart_waiter import smart_waiter
    from brain.os_tools import TOOL_REGISTRY, execute_os_tool

    assert "wait" in TOOL_REGISTRY
    assert "screenshot_clipboard" in TOOL_REGISTRY

    # Windows personal folders resolve deterministically without registry lookup
    assert app_indexer.resolve("downloads") is not None
    assert app_indexer.resolve("documents") is not None

    # wait_for_download skips .crdownload and picks completed non-empty file
    with tempfile.TemporaryDirectory() as dl:
        p = Path(dl)
        (p / "part.crdownload").write_bytes(b"123")
        (p / "report_final.pdf").write_bytes(b"%PDF-1.4 payload")
        res = smart_waiter.wait_for_download(directory=p, timeout_sec=2.0, stable_ms=50)
        assert res["success"] is True and res["name"] == "report_final.pdf"

    # tool_file_manage fix: TIER_2_CRITICAL check no longer raises AttributeError
    r_del = execute_os_tool("file_manage", {"action": "delete", "path": "some_secret.txt"})
    assert r_del["success"] is False

    # Window tiling runs clean Win+Left & Win+Right handoff
    with patch("automation.app_indexer.app_indexer.launch_or_focus", return_value={"success": True}), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk, \
         patch("automation.win32_input.win32_input.press_key"), \
         patch("time.sleep"):
        r_tile = os_controls.tile_windows_side_by_side("notepad", "edge")
        assert r_tile["success"] is True
        m_hk.assert_any_call(["win", "left"])
        m_hk.assert_any_call(["win", "right"])


def test_highlight_target_copy_screenshot_dib_and_orchestrator_hooks() -> None:
    from agent.omni_orchestrator import omni_orchestrator
    from automation.vision_som import SoMMark, vision_som

    fake_marks = [SoMMark(1, (300, 400, 120, 36), (360, 418), "Export GLB", "uia", 1.0, "Button")]
    published = []
    from core.event_bus import event_bus

    event_bus.subscribe("ui/som_marks", lambda ev: published.append(ev.payload))
    with patch.object(vision_som, "ground_screen", return_value=fake_marks):
        res_hl = vision_som.highlight_target("Export GLB")
    time.sleep(0.05)
    assert res_hl["success"] is True
    assert any(any(m.get("tag") == "Export GLB" for m in p.get("marks", [])) for p in published)

    # Copy screenshot to clipboard uses set_clipboard_dib without breaking "take a screenshot" file saver
    sample_bgr = np.full((120, 160, 3), 200, dtype=np.uint8)
    with patch("automation.vision_som.win32_input.set_clipboard_dib", return_value=True) as m_dib:
        r_ss = vision_som.copy_screenshot_to_clipboard(region=(10, 10, 64, 64), frame_bgr=sample_bgr)
        assert r_ss["success"] is True and r_ss["width"] == 64 and r_ss["height"] == 64
        m_dib.assert_called_once()
        assert len(m_dib.call_args.args[0]) > 40  # 40B BITMAPINFOHEADER + pixels

    # Handles locked/headless BitBlt access denial gracefully instead of crashing
    with patch("automation.vision_som.mss.MSS", side_effect=PermissionError("BitBlt denied")):
        r_locked = vision_som.copy_screenshot_to_clipboard()
        assert r_locked["success"] is False and r_locked["error"] == "CAPTURE_UNAVAILABLE"

    with patch.object(vision_som, "highlight_target", return_value={"success": True, "message": "Highlighted 'Save'."}), \
         patch.object(vision_som, "copy_screenshot_to_clipboard", return_value={"success": True, "message": "Copied screenshot."}), \
         patch("agent.omni_orchestrator.ultron_voice.speak"):
        rh = omni_orchestrator.execute_directive("highlight Save", origin_source="voice_stt")
        assert rh.success is True and "Highlighted" in rh.message
        rc = omni_orchestrator.execute_directive("copy screenshot", origin_source="voice_stt")
        assert rc.success is True and "Copied screenshot" in rc.message

