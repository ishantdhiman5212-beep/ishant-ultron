"""
Project Ultron JARVIS-SPEC v17 Verification Suite:
Tests persistent external window tracking (`last_external_hwnd`), Win32 clipboard-preserving
paste & Shift+Enter chat-safe multiline typing, UniversalScreenWriter (code/email/chat/doc),
expanded JARVIS `TOOL_REGISTRY` (`screen_write`, `mouse_act`, `clipboard`, `office_com`, `file_manage`,
`process_manage`, `browser_read`, `verify_screen`), multimodal ReAct vision loop, and routing.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.state_store import StateStore
from brain.os_tools import TOOL_REGISTRY, execute_os_tool
from brain.react_engine import AutonomousReActEngine


def test_state_store_tracks_last_external_hwnd_ignoring_ultron() -> None:
    store = StateStore()
    store.update_desktop(
        foreground_hwnd=424242,
        foreground_pid=999999,
        foreground_exe="notepad.exe",
        foreground_title="Untitled - Notepad",
    )
    ext = store.get_last_external_target()
    assert ext["hwnd"] == 424242
    assert ext["exe"] == "notepad.exe"

    # Switching focus back to Ultron itself must NOT overwrite last_external_hwnd
    store.update_desktop(
        foreground_hwnd=777777,
        foreground_pid=os.getpid(),
        foreground_exe="python.exe",
        foreground_title="U.L.T.R.O.N. Sovereign Intelligence Cockpit",
    )
    ext_after = store.get_last_external_target()
    assert ext_after["hwnd"] == 424242
    assert ext_after["exe"] == "notepad.exe"


def test_win32_unicode_surrogate_and_chat_multiline_paste_preserve_clipboard() -> None:
    from automation.win32_input import Win32InputInjector

    inj = Win32InputInjector()
    sent_batches = []
    with patch.object(inj, "_send_inputs", side_effect=lambda items: sent_batches.append(len(items)) or len(items)):
        # Emoji (>0xFFFF) + newline should serialize cleanly without OverflowError
        assert inj.send_unicode_text("Hi 🚀\nNext") is True
        assert sum(sent_batches) >= 16

    hotkeys = []
    clips = ["original-user-clip"]

    def fake_set(val: str) -> bool:
        clips[0] = val
        return True

    with patch.object(inj, "get_clipboard_text", side_effect=lambda: clips[0]), \
         patch.object(inj, "set_clipboard_text", side_effect=fake_set), \
         patch.object(inj, "send_hotkey", side_effect=lambda keys: hotkeys.append(list(keys)) or True), \
         patch.object(inj, "send_unicode_text", return_value=True), \
         patch.object(inj, "ensure_capslock_off", return_value=True):
        ok = inj.paste_text_preserve_clipboard("Generated essay body", restore_delay_s=0.01)
        assert ok is True
        assert clips[0] == "original-user-clip"
        assert ["ctrl", "v"] in hotkeys

        hotkeys.clear()
        ok_chat = inj.write_multiline_text("Line one\nLine two", chat_mode=True, speed="fast")
        assert ok_chat is True
        assert ["shift", "enter"] in hotkeys


def test_universal_screen_writer_generates_cleans_and_writes_to_last_external() -> None:
    from automation.screen_writer import UniversalScreenWriter

    writer = UniversalScreenWriter()
    assert writer.infer_app_mode("Code.exe", "main.py - Visual Studio Code") == "code"
    assert writer.infer_app_mode("msedge.exe", "WhatsApp - Personal") == "chat"
    assert writer.clean_generated_output("Here is your code:\n```python\nprint(123)\n```", "code") == "print(123)"

    fake_resp = MagicMock(text="```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n```", provider="groq")
    injected = {}

    with patch("automation.screen_writer.win32_input") as mock_win32, \
         patch("automation.screen_writer.state_store") as mock_store, \
         patch("brain.model_arbitrator.model_arbitrator.generate", return_value=fake_resp) as mock_gen, \
         patch.object(writer, "ensure_editable_focus", return_value=True), \
         patch.object(writer, "collect_screen_context", return_value="Visible UI text: main.py"):
        # Pretend foreground right now IS Ultron HUD, so it must fall back to last_external_hwnd
        mock_win32.get_foreground_info.side_effect = [
            {"hwnd": 111, "pid": os.getpid(), "exe": "python.exe", "title": "Ultron Cockpit"},
            {"hwnd": 222, "pid": 54321, "exe": "Code.exe", "title": "app.py - Visual Studio Code"},
        ]
        mock_store.get_last_external_target.return_value = {
            "hwnd": 222,
            "exe": "Code.exe",
            "title": "app.py - Visual Studio Code",
        }
        mock_win32.restore_last_external_focus.return_value = True
        mock_win32.focus_window.return_value = True
        mock_win32.write_multiline_text.side_effect = lambda txt, **kw: injected.update({"text": txt, **kw}) or True

        res = writer.generate_and_write("write fibonacci function on screen")
        assert res["success"] is True
        assert res["mode"] == "code"
        assert "def fib(n):" in injected["text"]
        assert "```" not in injected["text"]
        assert injected["chat_mode"] is False
        assert mock_gen.call_args.kwargs.get("refine_persona") is False


def test_expanded_os_tools_and_vision_react_loop() -> None:
    expected = {
        "screen_write", "mouse_act", "clipboard", "office_com",
        "browser_read", "file_manage", "process_manage", "verify_screen",
    }
    assert expected.issubset(set(TOOL_REGISTRY.keys()))

    # File manage copy/exists + system path delete guard
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "a.txt"
        dst = Path(tmp) / "b.txt"
        src.write_text("ultron-test", encoding="utf-8")
        r_cp = execute_os_tool("file_manage", {"action": "copy", "path": str(src), "dest": str(dst)})
        assert r_cp["success"] is True and dst.read_text(encoding="utf-8") == "ultron-test"
        r_blk = execute_os_tool("file_manage", {"action": "delete", "path": "C:\\Windows\\System32\\notepad.exe"})
        assert r_blk["success"] is False

    r_proc = execute_os_tool("process_manage", {"query": "python"})
    assert r_proc["success"] is True

    # Vision-grounded ReAct step attaches SoM legend + WebP bytes when goal involves UI/screen
    engine = AutonomousReActEngine()
    calls = []

    def fake_gen(prompt, **kwargs):
        calls.append({"prompt": prompt, "image_bytes": kwargs.get("image_bytes")})
        return MagicMock(
            provider="gemini",
            text='{"thought":"Inspected screen","phase":"VERIFY","tool":"process_manage","args":{"query":"python"},"done":true,"final_answer":"Verified screen and python process, Ishu."}',
        )

    with patch.object(engine, "_capture_compact_vision_bundle", return_value=(b"RIFFWEBP", "1|Button|Submit")), \
         patch("brain.react_engine.model_arbitrator.generate", side_effect=fake_gen):
        out = engine.run("check the Submit button on screen and verify python is running", max_iterations=3, allow_llm=True, use_vision=True)
        assert out.success is True
        assert calls[0]["image_bytes"] == b"RIFFWEBP"
        assert "1|Button|Submit" in calls[0]["prompt"]


def test_orchestrator_screen_writer_routing_and_legacy_preservation() -> None:
    from agent.omni_orchestrator import OmniOrchestrator

    orch = OmniOrchestrator()
    # Should trigger ScreenWriter cleanly
    assert orch._should_route_screen_writer("generate a leave application email and write it on my screen")[0] is True
    assert orch._should_route_screen_writer("write a formal cover letter in word") == (True, "word")
    assert orch._should_route_screen_writer("generate text for this and write the whole text")[0] is True
    assert orch._should_route_screen_writer("compose a birthday message in whatsapp") == (True, "whatsapp")

    # Legacy tests & Blender/filesystem intents MUST stay untouched
    assert orch._should_route_screen_writer("In Notepad, type Hello Ishu and save it")[0] is False
    assert orch._should_route_screen_writer("create file notes.txt on desktop")[0] is False
    assert orch._should_route_screen_writer("make a 3d model of a cube in blender")[0] is False
