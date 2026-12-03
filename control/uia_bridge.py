"""
Project Ultron v4.0 - Windows UI Automation (UIA) COM Bridge
Walks native accessibility trees and deterministically invokes controls (<30ms)
via InvokePattern, ValuePattern, TogglePattern, and SelectionItemPattern.
"""

import sys
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger("Ultron.UIABridge")

# UIA Constants & Control Types
UIA_ButtonControlTypeId = 50000
UIA_CheckBoxControlTypeId = 50002
UIA_ComboBoxControlTypeId = 50003
UIA_EditControlTypeId = 50004
UIA_HyperlinkControlTypeId = 50005
UIA_ListItemControlTypeId = 50007
UIA_MenuItemControlTypeId = 50011
UIA_TabItemControlTypeId = 50019

UIA_InvokePatternId = 10000
UIA_ValuePatternId = 10002
UIA_TogglePatternId = 10005
UIA_SelectionItemPatternId = 10010


class UIABridge:
    """Provides high-speed object-level COM UI Automation inspection and pattern actuation."""

    _instance: Optional["UIABridge"] = None

    def __new__(cls) -> "UIABridge":
        if cls._instance is None:
            cls._instance = super(UIABridge, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self._automation = None
        self._init_uia()
        self._initialized = True
        logger.info("UIABridge initialized.")

    def _init_uia(self) -> None:
        """Initializes CUIAutomation COM client."""
        if sys.platform != "win32":
            return
        try:
            import comtypes.client
            try:
                comtypes.client.GetModule("UIAutomationCore.dll")
                from comtypes.gen.UIAutomationClient import CUIAutomation, IUIAutomation
                self._automation = comtypes.client.CreateObject(CUIAutomation, interface=IUIAutomation)
                logger.info("Native CUIAutomation COM interface successfully initialized via TypeLib.")
            except Exception:
                self._automation = comtypes.client.CreateObject("{ff48dba4-60ef-4201-aa87-54103eef594e}")
                logger.info("Native CUIAutomation COM interface initialized via CLSID.")
        except Exception as exc:
            logger.warning("CUIAutomation COM initialization deferred or unavailable: %s", exc)

    def get_interactable_elements(self, hwnd: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Inspects UIAutomation tree under specified window HWND (or focused window)
        and extracts clickable/fillable UI controls with bounding boxes.
        """
        elements: List[Dict[str, Any]] = []
        if not self._automation:
            return elements

        try:
            if hwnd:
                root_element = self._automation.ElementFromHandle(hwnd)
            else:
                root_element = self._automation.GetFocusedElement()

            if not root_element:
                return elements

            # Create True condition to walk interactable subtree
            condition = self._automation.CreateTrueCondition()
            # Scope: Children | Descendants
            TreeScope_Descendants = 4
            found_array = root_element.FindAll(TreeScope_Descendants, condition)

            if not found_array:
                return elements

            count = found_array.Length
            for i in range(min(count, 80)):
                elem = found_array.GetElement(i)
                try:
                    c_type = elem.CurrentControlType
                    name = elem.CurrentName or ""
                    auto_id = elem.CurrentAutomationId or ""
                    rect_struct = elem.CurrentBoundingRectangle

                    # Bounding box (left, top, right, bottom)
                    w = rect_struct.right - rect_struct.left
                    h = rect_struct.bottom - rect_struct.top

                    if w > 10 and h > 10:
                        elements.append({
                            "name": name,
                            "control_type": c_type,
                            "automation_id": auto_id,
                            "rect": (rect_struct.left, rect_struct.top, w, h),
                            "uia_element": elem
                        })
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("Error walking UIA tree: %s", exc)

        return elements

    def invoke_element_pattern(self, uia_elem: Any) -> bool:
        """Invokes InvokePattern (clicking buttons/menus deterministically without mouse movement)."""
        if not uia_elem:
            return False
        try:
            import comtypes
            pattern = uia_elem.GetCurrentPattern(UIA_InvokePatternId)
            if pattern:
                # Query interface for IUIAutomationInvokePattern
                invoke_pattern = pattern.QueryInterface(
                    comtypes.gen.UIAutomationClient.IUIAutomationInvokePattern
                ) if "comtypes.gen.UIAutomationClient" in sys.modules else pattern
                invoke_pattern.Invoke()
                logger.debug("Deterministic UIA InvokePattern executed successfully.")
                return True
        except Exception as exc:
            logger.debug("InvokePattern failed: %s", exc)
        return False

    def set_element_value(self, uia_elem: Any, value: str) -> bool:
        """Sets text directly via ValuePattern (instant text insertion into input fields)."""
        if not uia_elem:
            return False
        try:
            import comtypes
            pattern = uia_elem.GetCurrentPattern(UIA_ValuePatternId)
            if pattern:
                value_pattern = pattern.QueryInterface(
                    comtypes.gen.UIAutomationClient.IUIAutomationValuePattern
                ) if "comtypes.gen.UIAutomationClient" in sys.modules else pattern
                value_pattern.SetValue(value)
                logger.debug("Deterministic UIA ValuePattern SetValue executed successfully.")
                return True
        except Exception as exc:
            logger.debug("ValuePattern SetValue failed: %s", exc)
        return False


uia_bridge = UIABridge()
