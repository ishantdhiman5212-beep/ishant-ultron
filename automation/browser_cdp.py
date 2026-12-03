"""
Project Ultron OMEGA-SPEC v5.0 - Persistent Chrome/Edge CDP Browser Controller
Provides authoritative tab management, DOM interaction, YouTube controls, and
URL navigation via Chrome DevTools Protocol (HTTP/WebSocket + Playwright attach)
with automatic UIA / Win32 Scan-Code fallback when CDP port 9222 is unavailable.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
import webbrowser
from typing import Any, Dict, List, Optional

from automation.win32_input import win32_input
from brain.memory_engine import memory_engine
from core.state_store import state_store

logger = logging.getLogger("Ultron.BrowserCDP")


class BrowserCDPController:
    """Persistent Chromium CDP controller with Win32 Scan-Code fallback."""

    def __init__(self, cdp_port: int = 9222) -> None:
        self.cdp_port = cdp_port
        self.base_url = f"http://127.0.0.1:{cdp_port}"

    def is_cdp_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/json/version", method="GET")
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_tabs(self) -> List[Dict[str, Any]]:
        try:
            req = urllib.request.Request(f"{self.base_url}/json/list", method="GET")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [t for t in data if t.get("type") == "page"]
        except Exception:
            return []

    def _eval_ws(self, ws_url: str, expression: str) -> Any:
        import websockets.sync.client as ws_sync

        with ws_sync.connect(ws_url, open_timeout=1.5, close_timeout=1.0) as conn:
            conn.send(json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {"expression": expression, "returnByValue": True}}))
            raw = conn.recv()
            parsed = json.loads(raw)
            return parsed.get("result", {}).get("result", {}).get("value")

    def _ensure_browser_foreground(self, timeout_sec: float = 2.0, wait_for_chrome: bool = False) -> bool:
        """Waits until Chrome (or Edge fallback) is visibly in the Windows foreground."""
        for browser in ("chrome", "msedge", "edge", "brave"):
            if win32_input.find_window_by_title_or_exe(browser):
                return win32_input.force_foreground_window(browser, timeout_sec=timeout_sec)
        if wait_for_chrome:
            return win32_input.force_foreground_window("chrome", timeout_sec=timeout_sec)
        return False

    def navigate_address_bar(self, url: str) -> Dict[str, Any]:
        """Win32 SendInput Ctrl+L address-bar navigation fallback when Chrome CDP 9222 is closed."""
        target = (url or "").strip()
        if not target:
            return {"success": False, "message": "Empty URL"}
        if not target.startswith(("http://", "https://")):
            target = "https://" + target
        focused = self._ensure_browser_foreground(timeout_sec=2.0)
        if not focused:
            return {"success": False, "mode": "fallback_scancode", "message": "No browser window in foreground"}
        win32_input.send_hotkey(["ctrl", "l"])
        time.sleep(0.06)
        win32_input.send_unicode_text(target)
        time.sleep(0.04)
        win32_input.send_hotkey(["enter"])
        memory_engine.record_tab_visit(target, target)
        state_store.update_desktop(active_browser_url=target, active_browser_title=target)
        return {"success": True, "mode": "fallback_scancode", "url": target, "message": f"Navigated to {target}"}

    def open_url(self, url: str, browser: str = "") -> Dict[str, Any]:
        target = (url or "").strip()
        if not target:
            return {"success": False, "message": "Empty URL"}
        if not target.startswith(("http://", "https://")):
            target = "https://" + target

        b_low = (browser or "").strip().lower()
        if self.is_cdp_available() and b_low in ("", "chrome"):
            try:
                encoded = urllib.parse.quote(target, safe=":/?&=%")
                req = urllib.request.Request(f"{self.base_url}/json/new?{encoded}", method="PUT")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    tab = json.loads(resp.read().decode("utf-8"))
                    memory_engine.record_tab_visit(str(tab.get("title", target)), target)
                    state_store.update_desktop(active_browser_url=target, active_browser_title=str(tab.get("title", target)))
                    return {"success": True, "mode": "cdp", "url": target, "tab_id": tab.get("id", ""), "message": f"Opened {target}"}
            except Exception as exc:
                logger.debug("CDP open_url fallback: %s", exc)

        # If a specific browser (e.g. Microsoft Edge) was requested, focus or launch URL directly inside it
        if b_low in ("edge", "msedge", "microsoft edge", "firefox", "brave"):
            try:
                import subprocess
                import sys
                from automation.app_indexer import app_indexer

                resolved = app_indexer.resolve(b_low)
                if resolved and resolved.target and resolved.target.lower().endswith(".exe") and sys.platform == "win32":
                    subprocess.Popen(
                        [resolved.target, target],
                        creationflags=0x08000000 | 0x00000008,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    memory_engine.record_tab_visit(target, target)
                    state_store.update_desktop(active_browser_url=target, active_browser_title=target)
                    return {"success": True, "mode": f"browser_{b_low}", "url": target, "message": f"Opened {target} in {resolved.name}"}
            except Exception as exc:
                logger.debug("Direct browser target launch fallback: %s", exc)

        # Fallback: focus Chrome if running, then open via default OS browser
        self._ensure_browser_foreground(timeout_sec=1.5)
        try:
            webbrowser.open_new_tab(target)
            memory_engine.record_tab_visit(target, target)
            state_store.update_desktop(active_browser_url=target, active_browser_title=target)
            return {"success": True, "mode": "fallback_shell", "url": target, "message": f"Opened {target}"}
        except Exception as exc:
            return {"success": False, "message": f"Failed opening URL: {exc}"}

    def search(self, query: str, engine: str = "google", browser: str = "") -> Dict[str, Any]:
        q_raw = (query or "").strip()
        q = urllib.parse.quote_plus(q_raw)
        if engine.lower() == "youtube":
            url = f"https://www.youtube.com/results?search_query={q}" if q_raw else "https://www.youtube.com"
        else:
            url = f"https://www.google.com/search?q={q}" if q_raw else "https://www.google.com"
        return self.open_url(url, browser=browser)

    def youtube_action(self, action: str = "search", query: str = "") -> Dict[str, Any]:
        act = (action or "search").lower()
        if act in ("search", "play") and query:
            res = self.search(query, engine="youtube")
            if act == "play" and self.is_cdp_available():
                tabs = self.list_tabs()
                yt_tabs = [t for t in tabs if "youtube" in str(t.get("url", "")).lower()]
                if yt_tabs and yt_tabs[-1].get("webSocketDebuggerUrl"):
                    try:
                        self._eval_ws(
                            yt_tabs[-1]["webSocketDebuggerUrl"],
                            "document.querySelector('ytd-video-renderer a#video-title')?.click()",
                        )
                    except Exception:
                        pass
            return res

        # Transport controls on active YouTube tab via CDP or ScanCode
        if self.is_cdp_available():
            tabs = [t for t in self.list_tabs() if "youtube" in str(t.get("url", "")).lower()]
            if tabs and tabs[0].get("webSocketDebuggerUrl"):
                js_map = {
                    "pause": "document.querySelector('video')?.pause()",
                    "resume": "document.querySelector('video')?.play()",
                    "mute": "(() => { const v=document.querySelector('video'); if(v) v.muted=true; })()",
                    "next": "document.querySelector('.ytp-next-button')?.click()",
                }
                js = js_map.get(act)
                if js:
                    try:
                        self._eval_ws(tabs[0]["webSocketDebuggerUrl"], js)
                        return {"success": True, "mode": "cdp", "message": f"YouTube {act} executed"}
                    except Exception:
                        pass

        if act in ("pause", "resume", "play_pause"):
            win32_input.send_hotkey(["k"])
        elif act == "mute":
            win32_input.send_hotkey(["m"])
        elif act == "next":
            win32_input.send_hotkey(["shift", "n"])
        return {"success": True, "mode": "fallback_scancode", "message": f"YouTube {act} sent"}

    def tab_control(self, action: str) -> Dict[str, Any]:
        act = (action or "new_tab").lower().replace(" ", "_")
        if act in ("change_tab", "switch_tab"):
            act = "next_tab"
        if self.is_cdp_available() and act == "close_tab":
            tabs = self.list_tabs()
            if tabs:
                tid = tabs[0].get("id")
                try:
                    req = urllib.request.Request(f"{self.base_url}/json/close/{tid}", method="GET")
                    with urllib.request.urlopen(req, timeout=1.5):
                        return {"success": True, "mode": "cdp", "message": f"Closed tab {tid}"}
                except Exception:
                    pass

        hotkey_map = {
            "new_tab": ["ctrl", "t"],
            "close_tab": ["ctrl", "w"],
            "next_tab": ["ctrl", "tab"],
            "previous_tab": ["ctrl", "shift", "tab"],
            "refresh_tab": ["ctrl", "r"],
            "reload_tab": ["ctrl", "r"],
        }
        keys = hotkey_map.get(act)
        if not keys:
            return {"success": False, "message": f"Unknown tab action: {act}"}
        self._ensure_browser_foreground(timeout_sec=2.0, wait_for_chrome=True)
        ok = win32_input.send_hotkey(keys)
        return {"success": ok, "mode": "fallback_scancode", "message": f"Tab action {act}"}

    def read_active_page(self, max_chars: int = 2500) -> Dict[str, Any]:
        """Reads active browser tab URL, title, visible text summary, and interactive inputs via CDP or foreground fallback."""
        if self.is_cdp_available():
            tabs = self.list_tabs()
            if tabs and tabs[0].get("webSocketDebuggerUrl"):
                ws_url = tabs[0]["webSocketDebuggerUrl"]
                js = (
                    "(() => ({"
                    "url: location.href, "
                    "title: document.title, "
                    "text: (document.body ? document.body.innerText : '').slice(0, " + str(int(max_chars)) + "), "
                    "inputs: Array.from(document.querySelectorAll('input,textarea,[contenteditable=true]')).slice(0,12).map(e => (e.placeholder || e.ariaLabel || e.name || e.tagName)).filter(Boolean)"
                    "}))()"
                )
                try:
                    data = self._eval_ws(ws_url, js)
                    if isinstance(data, dict):
                        return {"success": True, "mode": "cdp", **data}
                except Exception as exc:
                    logger.debug("read_active_page CDP error: %s", exc)
        fg = win32_input.get_foreground_info()
        snap = state_store.snapshot()
        return {
            "success": True,
            "mode": "foreground_metadata",
            "title": fg.get("title") or snap.desktop.active_browser_title,
            "url": snap.desktop.active_browser_url or "",
            "text": "",
            "inputs": [],
        }

    def dom_interact(self, action: str = "click", target: str = "", text: str = "") -> Dict[str, Any]:
        act = (action or "click").strip().lower()
        if self.is_cdp_available():
            tabs = self.list_tabs()
            if tabs and tabs[0].get("webSocketDebuggerUrl"):
                safe_target = json.dumps((target or "").lower())
                if act == "type" and text:
                    safe_text = json.dumps(str(text))
                    js = (
                        "(() => { const q = " + safe_target + "; const txt = " + safe_text + "; "
                        "let el = q ? Array.from(document.querySelectorAll('input,textarea,[contenteditable=true]')).find(e => ((e.placeholder||e.ariaLabel||e.name||e.id||'').toLowerCase().includes(q))) : document.activeElement; "
                        "if (!el) return false; el.focus(); "
                        "if (el.isContentEditable) { el.innerText = txt; } else { el.value = txt; } "
                        "el.dispatchEvent(new Event('input', {bubbles:true})); "
                        "el.dispatchEvent(new Event('change', {bubbles:true})); return true; })()"
                    )
                    try:
                        typed = bool(self._eval_ws(tabs[0]["webSocketDebuggerUrl"], js))
                        return {"success": typed, "mode": "cdp", "message": f"DOM type '{target}': {typed}"}
                    except Exception:
                        pass
                js = (
                    "(() => { const q = " + safe_target + "; "
                    "const els = Array.from(document.querySelectorAll('a,button,input,[role=button]')); "
                    "const hit = els.find(e => (e.innerText || e.ariaLabel || e.placeholder || '').toLowerCase().includes(q)); "
                    "if (hit) { hit.click(); return true; } return false; })()"
                )
                try:
                    clicked = bool(self._eval_ws(tabs[0]["webSocketDebuggerUrl"], js))
                    return {"success": clicked, "mode": "cdp", "message": f"DOM {act} '{target}': {clicked}"}
                except Exception:
                    pass
        return {"success": False, "mode": "cdp_unavailable", "message": f"CDP unavailable for DOM target '{target}'"}


browser_cdp = BrowserCDPController()
