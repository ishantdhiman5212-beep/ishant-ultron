"""
Project Ultron OMEGA-SPEC v5.0 - Native Windows UI Automation (UIA) Tree Slicer
Combines `uiautomation` / COM CUIAutomation with RapidFuzz element matching
and deterministic Invoke/Value/Toggle pattern actuation.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from typing import Any, Dict, List, Optional

from rapidfuzz import fuzz

from automation.win32_input import win32_input

logger = logging.getLogger("Ultron.WinUIA")


class WindowsUIAEngine:
    """High-speed Windows UI Automation element extractor and pattern invoker."""

    def __init__(self) -> None:
        self._com_uia: Any = None
        self._tls = threading.local()
        self._init_com()

    def _ensure_thread_com(self) -> None:
        """Initializes COM MTA (`CoInitializeEx(None, 0)`) once per worker thread before UIA calls."""
        if sys.platform != "win32":
            return
        if getattr(self._tls, "coinit_done", False):
            return
        try:
            ole32 = getattr(ctypes.windll, "ole32", None)
            if ole32 is not None:
                ole32.CoInitializeEx(None, 0)
        except Exception:
            pass
        self._tls.coinit_done = True

    def _init_com(self) -> None:
        if sys.platform != "win32":
            return
        self._ensure_thread_com()
        try:
            import comtypes.client

            try:
                comtypes.client.GetModule("UIAutomationCore.dll")
                from comtypes.gen.UIAutomationClient import CUIAutomation, IUIAutomation

                self._com_uia = comtypes.client.CreateObject(CUIAutomation, interface=IUIAutomation)
            except Exception:
                self._com_uia = comtypes.client.CreateObject("{ff48dba4-60ef-4201-aa87-54103eef594e}")
        except Exception as exc:
            logger.debug("UIA COM init note: %s", exc)

    def get_tree_elements(
        self,
        hwnd: Optional[int] = None,
        max_elements: int = 80,
        include_offscreen: bool = False,
    ) -> List[Dict[str, Any]]:
        """Slices visible, enabled interactable controls under `hwnd` (or foreground window)."""
        elements: List[Dict[str, Any]] = []
        if sys.platform != "win32":
            return elements
        self._ensure_thread_com()
        if self._com_uia is None:
            return elements

        try:
            root = (
                self._com_uia.ElementFromHandle(hwnd)
                if hwnd
                else self._com_uia.GetFocusedElement()
            )
            if not root:
                return elements

            cond = self._com_uia.CreateTrueCondition()
            if not include_offscreen:
                try:
                    c_en = self._com_uia.CreatePropertyCondition(30010, True)   # UIA_IsEnabledPropertyId
                    c_vis = self._com_uia.CreatePropertyCondition(30022, False)  # UIA_IsOffscreenPropertyId
                    cond = self._com_uia.CreateAndCondition(c_en, c_vis)
                except Exception:
                    cond = self._com_uia.CreateTrueCondition()

            found = root.FindAll(4, cond)  # TreeScope_Descendants = 4
            if not found:
                return elements

            cap = int(found.Length)
            scan_limit = min(cap, max_elements * 4)
            for i in range(scan_limit):
                if len(elements) >= max_elements:
                    break
                el = found.GetElement(i)
                try:
                    if not include_offscreen and bool(el.CurrentIsOffscreen):
                        continue
                    rect = el.CurrentBoundingRectangle
                    w = int(rect.right - rect.left)
                    h = int(rect.bottom - rect.top)
                    if w < 10 or h < 10:
                        continue
                    name = str(el.CurrentName or "").strip()
                    aid = str(el.CurrentAutomationId or "").strip()
                    if not name and not aid:
                        continue
                    elements.append(
                        {
                            "name": name,
                            "control_type": int(el.CurrentControlType),
                            "automation_id": aid,
                            "rect": (int(rect.left), int(rect.top), w, h),
                            "uia_element": el,
                        }
                    )
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("UIA slice note: %s", exc)
        return elements

    def element_from_point(self, x: int, y: int) -> Optional[Dict[str, Any]]:
        """Sub-millisecond UIA hit-test returning `name`, `control_type`, and `enabled` at `(x, y)`."""
        if sys.platform != "win32":
            return None
        self._ensure_thread_com()
        if self._com_uia is None:
            return None
        try:
            from ctypes import wintypes

            pt = wintypes.POINT(int(x), int(y))
            el = self._com_uia.ElementFromPoint(pt)
            if not el:
                return None
            return {
                "name": str(el.CurrentName or "").strip(),
                "automation_id": str(el.CurrentAutomationId or "").strip(),
                "control_type": int(el.CurrentControlType or 0),
                "enabled": bool(el.CurrentIsEnabled),
            }
        except Exception:
            return None

    def click_or_type(self, action: str = "click", target: str = "", text: str = "") -> Dict[str, Any]:
        """
        Finds best fuzzy matching UIA element by Name/AutomationId, scrolls it into view, and
        executes native UIA patterns (`Invoke`, `Toggle`, `ExpandCollapse`, `SelectionItem`, `Value`)
        with pointer-borrowing Win32 fallback.
        """
        elements = self.get_tree_elements(max_elements=80)
        q = (target or "").strip().lower()
        act = (action or "click").strip().lower()
        best_el: Optional[Dict[str, Any]] = None
        best_score = 0.0

        for item in elements:
            label = f"{item.get('name', '')} {item.get('automation_id', '')}".strip().lower()
            if not label:
                continue
            score = fuzz.WRatio(q, label)
            if score > best_score:
                best_score = score
                best_el = item

        if best_el is None or best_score < 60.0:
            return {"success": False, "message": f"UIA control '{target}' not found"}

        el_obj = best_el.get("uia_element")
        x, y, w, h = best_el["rect"]
        cx, cy = x + w // 2, y + h // 2

        # Scroll offscreen/overflow items cleanly into view first when supported
        if el_obj is not None:
            try:
                sp = el_obj.GetCurrentPattern(10017)  # UIA_ScrollItemPatternId
                if sp is not None:
                    sp.ScrollIntoView()
            except Exception:
                pass

        if act in ("type", "set_value") and text:
            if el_obj is not None:
                try:
                    vp = el_obj.GetCurrentPattern(10002)  # UIA_ValuePatternId
                    if vp is not None and not bool(getattr(vp, "CurrentIsReadOnly", False)):
                        vp.SetValue(str(text))
                        return {"success": True, "message": f"UIA ValuePattern set on '{best_el['name']}'", "rect": best_el["rect"]}
                except Exception:
                    pass
            win32_input.borrow_pointer_and_click(cx, cy, restore_pointer=False)
            win32_input.send_unicode_text(text)
            return {"success": True, "message": f"UIA typed into '{best_el['name']}'", "rect": best_el["rect"]}

        if act == "toggle" and el_obj is not None:
            try:
                tp = el_obj.GetCurrentPattern(10015)  # UIA_TogglePatternId
                if tp is not None:
                    tp.Toggle()
                    return {"success": True, "message": f"Toggled UIA '{best_el['name']}'", "rect": best_el["rect"]}
            except Exception:
                pass

        if act in ("expand", "collapse") and el_obj is not None:
            try:
                ep = el_obj.GetCurrentPattern(10005)  # UIA_ExpandCollapsePatternId
                if ep is not None:
                    if act == "expand":
                        ep.Expand()
                    else:
                        ep.Collapse()
                    return {"success": True, "message": f"{act.title()}ed UIA '{best_el['name']}'", "rect": best_el["rect"]}
            except Exception:
                pass

        if act == "select" and el_obj is not None:
            try:
                sel = el_obj.GetCurrentPattern(10010)  # UIA_SelectionItemPatternId
                if sel is not None:
                    sel.Select()
                    return {"success": True, "message": f"Selected UIA '{best_el['name']}'", "rect": best_el["rect"]}
            except Exception:
                pass

        # Try native InvokePattern / Toggle / Selection fallback before pointer-borrowed Win32 click
        if el_obj is not None:
            for pat_id, fn_name in ((10000, "Invoke"), (10015, "Toggle"), (10010, "Select")):
                try:
                    pat = el_obj.GetCurrentPattern(pat_id)
                    if pat is not None and hasattr(pat, fn_name):
                        getattr(pat, fn_name)()
                        return {"success": True, "message": f"UIA {fn_name} '{best_el['name']}'", "rect": best_el["rect"]}
                except Exception:
                    continue

        ok = win32_input.borrow_pointer_and_click(cx, cy)
        return {"success": ok, "message": f"Clicked UIA '{best_el['name']}' at ({cx}, {cy})", "rect": best_el["rect"]}


win_uia = WindowsUIAEngine()
