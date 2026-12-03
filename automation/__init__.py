"""Project Ultron OMEGA-SPEC v5.0 - Windows Automation Package."""

from __future__ import annotations

from automation.app_indexer import IndexedApp, WindowsAppIndexer, app_indexer
from automation.browser_cdp import BrowserCDPController, browser_cdp
from automation.gui_agent_loop import GUIActionLoop, gui_agent_loop
from automation.live_screen_observer import LiveScreenObserver, LiveScreenScene, live_screen_observer
from automation.os_controls import OSControlsEngine, os_controls
from automation.ui_spatial_cache import UISpatialCache, ui_spatial_cache
from automation.vision_som import SoMMark, VisionSoMEngine, compute_iou, nms_fuse_boxes, vision_som
from automation.win32_input import Win32InputInjector, win32_input
from automation.win_uia import WindowsUIAEngine, win_uia

__all__ = [
    "Win32InputInjector",
    "win32_input",
    "IndexedApp",
    "WindowsAppIndexer",
    "app_indexer",
    "BrowserCDPController",
    "browser_cdp",
    "WindowsUIAEngine",
    "win_uia",
    "OSControlsEngine",
    "os_controls",
    "SoMMark",
    "VisionSoMEngine",
    "compute_iou",
    "nms_fuse_boxes",
    "vision_som",
    "LiveScreenObserver",
    "LiveScreenScene",
    "live_screen_observer",
    "UISpatialCache",
    "ui_spatial_cache",
    "GUIActionLoop",
    "gui_agent_loop",
]
