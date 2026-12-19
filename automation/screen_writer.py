"""
Project Ultron JARVIS-SPEC - Universal On-Screen AI Writer & Content Injector
Detects any active (or last external) application on Windows, reads compact visible UI
context, generates complete app-tailored text/code/emails/messages, focuses the right
editable control, and writes the entire content directly onto the user's screen cleanly.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
import time
from ctypes import wintypes
from typing import Any, Dict, List, Optional, Tuple

from automation.win32_input import win32_input
from core.event_bus import event_bus
from core.state_store import state_store

logger = logging.getLogger("Ultron.ScreenWriter")

_OWN_PID = os.getpid()

_CHAT_HINTS = (
    "whatsapp", "discord", "slack", "teams", "telegram", "messenger",
    "signal", "chatgpt", "claude", "gemini", "messages", "wechat",
)

_CODE_HINTS = (
    "code.exe", "vscode", "visual studio", "pycharm", "intellij", "idea64",
    "sublime", "notepad++", "cursor", "windsurf", "neovim", "nvim",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".cpp", ".c", ".java", ".rs", ".go",
)

_TERMINAL_HINTS = (
    "cmd.exe", "powershell", "pwsh", "windowsterminal", "wt.exe", "mintty", "bash",
)

_EMAIL_HINTS = (
    "outlook", "gmail", "mail", "thunderbird", "proton", "compose",
)

_DOC_HINTS = (
    "winword", "word", "docs", "google docs", "notion", "obsidian", "notepad",
    "wordpad", "libreoffice", "soffice", "writer", "onenote",
)


class _RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class _GUITHREADINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", _RECT),
    ]


class UniversalScreenWriter:
    """Writes AI-generated or literal content directly into any open desktop or web app."""

    @staticmethod
    def is_chat_app(exe: str, title: str) -> bool:
        blob = f"{exe} {title}".lower()
        return any(h in blob for h in _CHAT_HINTS)

    @staticmethod
    def is_terminal_app(exe: str, title: str = "") -> bool:
        blob = f"{exe} {title}".lower()
        return any(h in blob for h in _TERMINAL_HINTS)

    @staticmethod
    def infer_app_mode(exe: str, title: str) -> str:
        blob = f"{exe} {title}".lower()
        if any(h in blob for h in _CODE_HINTS):
            return "code"
        if any(h in blob for h in _TERMINAL_HINTS):
            return "terminal"
        if any(h in blob for h in _CHAT_HINTS):
            return "chat"
        if any(h in blob for h in _EMAIL_HINTS):
            return "email"
        if any(h in blob for h in _DOC_HINTS):
            return "document"
        return "general"

    def _is_own_or_ignored(self, info: Dict[str, Any]) -> bool:
        hwnd = int(info.get("hwnd", 0) or 0)
        pid = int(info.get("pid", 0) or 0)
        title = (info.get("title") or "").strip().lower()
        exe = (info.get("exe") or "").strip().lower()
        if hwnd <= 0 or (pid and pid == _OWN_PID):
            return True
        if "ultron" in title or "ultron" in exe:
            return True
        if title in {"", "program manager", "windows input experience", "search", "start", "task switching"}:
            return True
        return False

    def resolve_target_window(
        self,
        target_app: str = "",
        target_hwnd: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Resolves and focuses the intended destination window:
        1. Explicit `target_app` name (focus existing window, or launch if needed).
        2. Explicit `target_hwnd` if valid.
        3. Current foreground external window.
        4. Tracked `last_external_hwnd` (essential when invoked from Ultron HUD).
        """
        req_app = (target_app or "").strip()
        if req_app:
            found_hwnd = win32_input.find_window_by_title_or_exe(req_app)
            if found_hwnd:
                win32_input.focus_window(int(found_hwnd))
                win32_input.force_foreground_window(req_app, timeout_sec=0.9)
                time.sleep(0.08)
                fg = win32_input.get_foreground_info()
                if not self._is_own_or_ignored(fg):
                    return {**fg, "source": "explicit_existing", "focused_ok": True}
                if win32_input.is_window_valid(int(found_hwnd)):
                    return {
                        "hwnd": int(found_hwnd),
                        "exe": f"{req_app}.exe" if "." not in req_app else req_app,
                        "title": win32_input._safe_window_title(int(found_hwnd)) or req_app,
                        "pid": 0,
                        "rect": win32_input.get_window_rect(int(found_hwnd)),
                        "source": "explicit_hwnd_fallback",
                        "focused_ok": False,
                    }
            # Try launching via LaptopController if not currently open
            try:
                from control.laptop_controller import laptop_controller
                ok_launch, _ = laptop_controller.resolve_and_launch_app(req_app)
                if ok_launch:
                    deadline = time.perf_counter() + 2.5
                    while time.perf_counter() < deadline:
                        time.sleep(0.15)
                        fg = win32_input.get_foreground_info()
                        if not self._is_own_or_ignored(fg):
                            return {**fg, "source": "explicit_launched", "focused_ok": True}
            except Exception as exc:
                logger.debug("ScreenWriter launch fallback note: %s", exc)

        if target_hwnd and win32_input.is_window_valid(int(target_hwnd)):
            win32_input.focus_window(int(target_hwnd))
            time.sleep(0.08)
            fg = win32_input.get_foreground_info()
            if not self._is_own_or_ignored(fg):
                return {**fg, "source": "target_hwnd", "focused_ok": True}

        fg_now = win32_input.get_foreground_info()
        if not self._is_own_or_ignored(fg_now):
            return {**fg_now, "source": "current_foreground", "focused_ok": True}

        # Current foreground is Ultron HUD or overlay -> restore last active external app!
        ext = state_store.get_last_external_target()
        ext_hwnd = int(ext.get("hwnd", 0) or 0)
        if ext_hwnd and win32_input.restore_last_external_focus():
            time.sleep(0.09)
            fg_restored = win32_input.get_foreground_info()
            if not self._is_own_or_ignored(fg_restored):
                return {**fg_restored, "source": "last_external_hwnd", "focused_ok": True}
            # Window restored at OS level even if WM title lags slightly
            return {
                "hwnd": ext_hwnd,
                "exe": ext.get("exe", ""),
                "title": ext.get("title", ""),
                "pid": 0,
                "rect": win32_input.get_window_rect(ext_hwnd),
                "source": "last_external_hwnd",
                "focused_ok": True,
            }

        return {
            "hwnd": int(fg_now.get("hwnd", 0) or 0),
            "exe": str(fg_now.get("exe", "") or ""),
            "title": str(fg_now.get("title", "") or ""),
            "pid": int(fg_now.get("pid", 0) or 0),
            "rect": fg_now.get("rect", (0, 0, 1920, 1080)),
            "source": "unresolved",
            "focused_ok": False,
        }

    def _has_active_caret(self, hwnd: int) -> bool:
        """Fast Win32 GetGUIThreadInfo check (~0.05ms) to detect an active text caret."""
        if sys.platform != "win32" or not hwnd or not win32_input.user32:
            return False
        try:
            tid = int(win32_input.user32.GetWindowThreadProcessId(int(hwnd), None))
            if not tid:
                return False
            info = _GUITHREADINFO(cbSize=ctypes.sizeof(_GUITHREADINFO))
            if win32_input.user32.GetGUIThreadInfo(tid, ctypes.byref(info)):
                return bool(info.hwndCaret)
        except Exception:
            pass
        return False

    def _is_uia_focus_editable(self) -> bool:
        """Detects UIA-focused Edit/Document controls (important for Chromium/Electron/VS Code where Win32 caret may be virtual)."""
        if sys.platform != "win32":
            return False
        try:
            from automation.win_uia import win_uia

            win_uia._ensure_thread_com()
            uia = win_uia._com_uia
            if not uia:
                return False
            el = uia.GetFocusedElement()
            if not el:
                return False
            ct = int(el.CurrentControlType or 0)
            if ct in (50004, 50030):  # UIA Edit or Document
                return True
            try:
                vp = el.GetCurrentPattern(10002)  # UIA_ValuePatternId
                if vp is not None and not bool(vp.CurrentIsReadOnly):
                    return True
            except Exception:
                pass
        except Exception:
            pass
        return False

    def ensure_editable_focus(self, hwnd: int, exe: str = "", title: str = "") -> bool:
        """
        If target window has no active text caret or editable UIA focus yet, locates the
        largest/most relevant UIA Edit (50004) or Document (50030) control inside `hwnd` and clicks into it.
        """
        if not hwnd:
            return False
        if self._has_active_caret(hwnd) or self._is_uia_focus_editable():
            return True

        try:
            from automation.win_uia import win_uia

            elements = win_uia.get_tree_elements(hwnd=hwnd, max_elements=65)
            edit_cands: List[Tuple[float, Tuple[int, int, int, int], Any]] = []
            for el in elements:
                ct = int(el.get("control_type", 0) or 0)
                if ct not in (50004, 50030):  # UIA Edit or Document
                    continue
                rect = el.get("rect", (0, 0, 0, 0))
                x, y, w, h = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
                if w < 40 or h < 18:
                    continue
                area = float(w * h)
                name_low = f"{el.get('name', '')} {el.get('automation_id', '')}".lower()
                # Prioritize compose/message/editor boxes over small search/address bars
                if any(k in name_low for k in ("address", "search", "find")):
                    area *= 0.15
                elif any(k in name_low for k in ("message", "body", "editor", "document", "compose", "text", "note")):
                    area *= 2.5
                edit_cands.append((area, (x, y, w, h), el.get("uia_element")))

            if edit_cands:
                edit_cands.sort(key=lambda item: item[0], reverse=True)
                _, (bx, by, bw, bh), uia_el = edit_cands[0]
                if uia_el is not None:
                    try:
                        uia_el.SetFocus()
                    except Exception:
                        pass
                cx = bx + min(bw // 2, 180)
                cy = by + min(bh // 2, 80)
                win32_input.ballistic_move_and_click(cx, cy, button="left", target_w=max(24, min(bw, 120)))
                time.sleep(0.05)
                return True
        except Exception as exc:
            logger.debug("ensure_editable_focus UIA probe note: %s", exc)
        return False

    def collect_screen_context(self, hwnd: int, exe: str, title: str) -> str:
        """Collects compact, zero-VRAM visible context from UIA labels, cached SoM, and browser tab."""
        lines: List[str] = []
        try:
            from automation.win_uia import win_uia
            elems = win_uia.get_tree_elements(hwnd=hwnd, max_elements=35)
            snippets: List[str] = []
            seen = set()
            for el in elems:
                txt = str(el.get("name", "") or "").strip().replace("\n", " ")
                if 3 <= len(txt) <= 120 and txt not in seen:
                    seen.add(txt)
                    snippets.append(txt[:90])
                if len(snippets) >= 12:
                    break
            if snippets:
                lines.append("Visible UI text: " + " | ".join(snippets)[:500])
        except Exception:
            pass

        try:
            scene = state_store.get_live_scene()
            if scene is not None:
                elems = getattr(scene, "elements", None) or []
                ocr_snips = [
                    str(getattr(e, "label", "") or "").strip()
                    for e in elems[:12]
                    if str(getattr(e, "label", "") or "").strip()
                ]
                if ocr_snips:
                    lines.append("Screen tags: " + " | ".join(ocr_snips)[:350])
        except Exception:
            pass

        if any(b in exe.lower() for b in ("chrome", "msedge", "brave", "firefox")):
            snap = state_store.snapshot()
            if snap.desktop.active_browser_url:
                lines.append(f"Browser URL: {snap.desktop.active_browser_url[:140]}")

        return "\n".join(lines)[:800]

    @staticmethod
    def clean_generated_output(raw_text: str, mode: str) -> str:
        """Strips conversational LLM preambles and accidental Markdown code fences."""
        text = (raw_text or "").strip()
        if not text:
            return ""
        # Strip leading markdown fenced code block if the entire output is wrapped in ```
        fence_m = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```$", text, flags=re.DOTALL)
        if fence_m:
            text = fence_m.group(1).strip()
        elif mode in ("code", "terminal", "general", "document", "email", "chat"):
            # Strip common assistant wrapper lines
            lines = text.splitlines()
            if lines and re.match(r"^(?:sure|here(?:'s| is)|certainly|of course)[^:]{0,60}:\s*$", lines[0].strip(), re.I):
                lines = lines[1:]
                text = "\n".join(lines).strip()
                fence_m2 = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```$", text, flags=re.DOTALL)
                if fence_m2:
                    text = fence_m2.group(1).strip()
        return text

    def generate_text_for_context(
        self,
        instruction: str,
        *,
        exe: str = "",
        title: str = "",
        screen_context: str = "",
    ) -> Tuple[str, str]:
        """Uses Hydra Model Arbitrator to synthesize complete, ready-to-type content with zero Ultron chatter."""
        mode = self.infer_app_mode(exe, title)
        sys_prompt = (
            "You are an expert on-screen ghostwriter inside Windows.\n"
            "Output ONLY the exact final content that should be typed directly into the target application.\n"
            "Rules:\n"
            "1. NO conversational preamble ('Sure, here is...'), NO explanations, NO closing commentary.\n"
            "2. Match formatting strictly to the target application mode:\n"
            "   - code: valid, clean, runnable source code with proper indentation and NO surrounding ``` backticks.\n"
            "   - email: clean Subject (if blank compose) + greeting + well-structured paragraphs + sign-off.\n"
            "   - chat: natural concise tone without markdown headers.\n"
            "   - document: complete, well-structured, polished writing.\n"
            "3. Fulfill the user's request completely without placeholders unless genuinely unknown."
        )
        prompt = (
            f"Target Application: {exe or 'Unknown'} | Window Title: {title or 'Untitled'} | Mode: {mode}\n"
            + (f"Context on Screen:\n{screen_context}\n" if screen_context else "")
            + f"\nUser Request: {instruction.strip()}"
        )

        from brain.model_arbitrator import model_arbitrator

        resp = model_arbitrator.generate(
            prompt,
            system_prompt=sys_prompt,
            json_mode=False,
            max_tokens=1600,
            refine_persona=False,
        )
        cleaned = self.clean_generated_output(resp.text or "", mode)
        if not cleaned:
            cleaned = instruction.strip()
        return cleaned, mode

    def generate_and_write(
        self,
        instruction: str,
        *,
        target_app: str = "",
        target_hwnd: Optional[int] = None,
        literal_text: Optional[str] = None,
        speed: str = "fast",
        clear_existing: bool = False,
        ensure_focus_input: bool = True,
    ) -> Dict[str, Any]:
        """
        End-to-end JARVIS Screen Writer pipeline:
        Resolves external app -> focuses editable field -> collects compact context ->
        generates complete content (or uses literal_text) -> injects smoothly on screen -> verifies.
        """
        t0 = time.perf_counter()
        target_info = self.resolve_target_window(target_app=target_app, target_hwnd=target_hwnd)
        hwnd = int(target_info.get("hwnd", 0) or 0)
        exe = str(target_info.get("exe", "") or "")
        title = str(target_info.get("title", "") or "")

        if not hwnd or self._is_own_or_ignored(target_info):
            return {
                "success": False,
                "message": "No target external window is open to write into, Ishu. Open an app or name one like 'in Notepad'.",
                "target": target_info,
                "written_chars": 0,
            }

        if ensure_focus_input:
            self.ensure_editable_focus(hwnd, exe=exe, title=title)

        screen_ctx = "" if literal_text is not None else self.collect_screen_context(hwnd, exe, title)

        if literal_text is not None:
            content = str(literal_text)
            mode = self.infer_app_mode(exe, title)
        else:
            content, mode = self.generate_text_for_context(
                instruction,
                exe=exe,
                title=title,
                screen_context=screen_ctx,
            )

        if not content:
            return {
                "success": False,
                "message": "Could not generate text content to write on screen, Ishu.",
                "target": target_info,
                "written_chars": 0,
            }

        # Re-assert focus & verify physical operator takeover before typing (OpenSky InputGuard)
        try:
            from automation.input_stability_guard import input_stability_guard

            if input_stability_guard.is_mouse_button_pressed() or input_stability_guard.is_user_typing():
                return {
                    "success": False,
                    "message": "Paused: operator input active before writing onto screen, Ishu.",
                    "target": target_info,
                    "written_chars": 0,
                }
        except Exception:
            pass

        win32_input.focus_window(hwnd)
        time.sleep(0.03)
        try:
            if sys.platform == "win32" and win32_input.is_window_valid(hwnd):
                fg_now = int((win32_input.get_foreground_info() or {}).get("hwnd") or 0)
                if fg_now and fg_now != hwnd:
                    return {
                        "success": False,
                        "message": "Paused: foreground window shifted before text could be written.",
                        "target": target_info,
                        "written_chars": 0,
                    }
        except Exception:
            pass

        if clear_existing:
            win32_input.send_hotkey(["ctrl", "a"])
            time.sleep(0.03)
            win32_input.press_key("backspace")
            time.sleep(0.02)

        chat_mode = self.is_chat_app(exe, title)
        terminal_mode = self.is_terminal_app(exe, title)
        written_ok = win32_input.write_multiline_text(
            content,
            chat_mode=chat_mode,
            speed=speed,
            allow_paste=not terminal_mode,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        payload = {
            "success": bool(written_ok),
            "target_exe": exe,
            "target_title": title,
            "hwnd": hwnd,
            "mode": mode,
            "chat_mode": chat_mode,
            "written_chars": len(content),
            "preview": content[:140],
            "elapsed_ms": elapsed_ms,
        }
        try:
            event_bus.publish_sync("screen_writer/completed", payload, source="screen_writer")
        except Exception:
            pass

        msg_target = exe or title or "active window"
        return {
            **payload,
            "message": (
                f"Written {len(content)} characters into {msg_target} ({mode} mode), Ishu."
                if written_ok
                else f"Attempted writing into {msg_target}, but Win32 input injection reported partial delivery."
            ),
        }


screen_writer = UniversalScreenWriter()
