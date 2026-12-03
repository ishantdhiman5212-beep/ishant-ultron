"""
Project Ultron v4.0 - Chrome DevTools Protocol (CDP) Browser Bridge
Direct DOM manipulation, JavaScript evaluation, tab management, and high-speed
headless or visual automation for Chrome, Edge, and Brave browsers.
"""

import json
import logging
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional

logger = logging.getLogger("Ultron.CDPBrowserBridge")


class CDPBrowserBridge:
    """Controls Chromium-based browsers (Chrome/Edge/Brave) directly via DevTools Protocol."""

    def __init__(self, cdp_port: int = 9222) -> None:
        self.cdp_port = cdp_port
        self.base_url = f"http://127.0.0.1:{cdp_port}"

    def is_cdp_available(self) -> bool:
        """Checks if browser remote debugging port is open and listening."""
        try:
            req = urllib.request.Request(f"{self.base_url}/json/version", method="GET")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_open_tabs(self) -> List[Dict[str, Any]]:
        """Queries list of active browser tabs via CDP JSON API."""
        try:
            req = urllib.request.Request(f"{self.base_url}/json/list", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [tab for tab in data if tab.get("type") == "page"]
        except Exception as exc:
            logger.debug("Could not list browser tabs via CDP: %s", exc)
            return []

    def open_new_tab(self, url: str) -> Optional[Dict[str, Any]]:
        """Opens a new tab navigating directly to the requested URL."""
        try:
            target_url = f"{self.base_url}/json/new?{urllib.parse.quote(url)}"
            req = urllib.request.Request(target_url, method="PUT")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.error("Failed to open new tab via CDP: %s", exc)
            return None

    def close_tab(self, tab_id: str) -> bool:
        """Closes a specific browser tab by target ID."""
        try:
            target_url = f"{self.base_url}/json/close/{tab_id}"
            req = urllib.request.Request(target_url, method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception as exc:
            logger.error("Failed to close tab %s: %s", tab_id, exc)
            return False

    def evaluate_javascript_on_tab(self, tab_ws_url: str, js_code: str) -> Optional[Any]:
        """
        Executes JavaScript directly in the browser tab runtime context via WebSocket.
        """
        try:
            import websocket
            ws = websocket.create_connection(tab_ws_url, timeout=3.0)
            msg = {
                "id": 1,
                "method": "Runtime.evaluate",
                "params": {
                    "expression": js_code,
                    "returnByValue": True
                }
            }
            ws.send(json.dumps(msg))
            resp = json.loads(ws.recv())
            ws.close()
            return resp.get("result", {}).get("result", {}).get("value")
        except Exception as exc:
            logger.debug("Failed evaluating JS via CDP WebSocket: %s", exc)
            return None


cdp_bridge = CDPBrowserBridge()
