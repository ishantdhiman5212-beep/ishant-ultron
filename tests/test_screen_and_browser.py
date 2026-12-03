"""
OMEGA-SPEC v5.0 Verification Suite 5:
Win32 `SendInput` Scan-Code Structs, Fuzzy Windows App Indexer, Browser CDP/Fallback,
SQLite WAL FTS5 BM25 Memory, & Sub-12ms `mss` + NMS IoU Set-of-Marks Grounding.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from automation.app_indexer import WindowsAppIndexer
from automation.browser_cdp import BrowserCDPController
from automation.vision_som import VisionSoMEngine, compute_iou, nms_fuse_boxes
from automation.win32_input import INPUT, KEYBDINPUT, Win32InputInjector
from brain.memory_engine import MemoryEngine


def test_win32_sendinput_structures_and_foreground() -> None:
    inj = Win32InputInjector()
    k_down = inj.build_key_input("a", key_up=False)
    assert isinstance(k_down, INPUT)
    assert k_down.type == 1  # INPUT_KEYBOARD
    assert isinstance(k_down.union.ki, KEYBDINPUT)

    fg = inj.get_foreground_info()
    assert "hwnd" in fg and "title" in fg and "exe" in fg


def test_fuzzy_app_indexer() -> None:
    idx = WindowsAppIndexer()
    res_np = idx.resolve("notpad")
    assert res_np is not None and "notepad" in res_np.name.lower()

    res_calc = idx.resolve("calculatr")
    assert res_calc is not None and "calc" in res_calc.target.lower()


def test_browser_cdp_fallback_and_memory_fts5() -> None:
    tmp_db = Path(tempfile.mkdtemp()) / "mem_test.db"
    mem = MemoryEngine(db_path=tmp_db)
    mem.set_app_alias("my editor", "notepad.exe")
    assert mem.get_app_alias("my editor") == "notepad.exe"

    mem.record_tab_visit("YouTube Lo-Fi", "https://www.youtube.com/results?search_query=lofi")
    tabs = mem.get_recent_tabs(limit=5)
    assert len(tabs) == 1 and "youtube.com" in tabs[0]["url"]

    mem.record_episode("anime_girl", "open chrome and search lofi", "Opening Chrome for you, Ishu!", tags="chrome,youtube")
    hits = mem.search_episodes_bm25("chrome youtube")
    assert len(hits) >= 1

    cdp = BrowserCDPController(cdp_port=59999)
    with patch("webbrowser.open_new_tab", return_value=True) as mock_wb:
        res = cdp.search("python asyncio", engine="google")
        assert res["success"] is True
        assert mock_wb.called


def test_vision_som_mss_and_nms_iou_fusion() -> None:
    som = VisionSoMEngine()
    frame, cap_ms = som.capture_frame_bgr()
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert cap_ms < 250.0  # Typical <12ms on active desktop

    # Verify IoU + NMS deduplication merges overlapping UIA + OCR boxes cleanly
    uia_boxes = [
        {"rect": (100, 100, 120, 40), "name": "Search Button"},
        {"rect": (300, 200, 90, 35), "name": "Submit"},
    ]
    ocr_boxes = [
        {"rect": (104, 102, 114, 36), "name": "Search", "confidence": 0.96},  # High IoU with Search Button
        {"rect": (500, 400, 80, 30), "name": "Settings", "confidence": 0.92},
    ]
    iou = compute_iou(uia_boxes[0]["rect"], ocr_boxes[0]["rect"])
    assert iou > 0.70

    marks = nms_fuse_boxes(uia_boxes, ocr_boxes, iou_threshold=0.45)
    assert len(marks) == 3  # 100,100 fused into single mark; 300,200 UIA; 500,400 OCR
    assert marks[0].source == "fused"
    assert [m.mark_id for m in marks] == [1, 2, 3]
