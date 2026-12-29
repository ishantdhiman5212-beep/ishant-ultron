"""
Project Ultron NOCA-AEGIS v37.0 Verification Suite (`tests/test_noca_aegis_v37.py`):
Verifies all 5 NVIDIA NOCA architectural upgrades integrated into Project Ultron:
  1. Observation-bound `state_id` locking & fail-closed VisualPreflight + occlusion/bounds checks
  2. Bounded ActionIdempotencyGuard (no duplicate clicks/writes & conflict detection)
  3. Conservative schema-aware Tool Argument Repair (containers unwrapped, free text preserved, NaN/dup rejected)
  4. Pixel-accurate non-mutating `zoom_screenshot` + inverse screen coordinate mapping in GUIActionLoop
  5. Compact StepLedgerRenderer + independent CompletionAssessor evidence gate + recursive AuditLedger redaction
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from automation.gui_agent_loop import GUIActionLoop
from automation.live_screen_observer import LiveScreenObserver, LiveScreenScene, _encode_webp_bytes
from automation.vision_som import SoMMark, vision_som
from automation.visual_preflight import (
    ActionIdempotencyGuard,
    PreflightErrorCode,
    VisualPreflightService,
    Win32PreflightSnapshot,
)
from brain.assessor_gate import CompletionAssessor, StepLedgerRenderer
from brain.os_tools import TOOL_REGISTRY, execute_os_tool
from brain.react_engine import AutonomousReActEngine, ReActStepTrace
from brain.streaming_json_fsm import READ_ONLY_SPECULATIVE_TOOLS
from core.audit_ledger import AuditLedger
from core.state_store import state_store
from security.argument_repair import repair_tool_arguments
from security.privacy_redactor import PrivacyRedactor


def test_01_live_scene_assigns_state_id_and_preflight_blocks_stale_or_occluded() -> None:
    obs = LiveScreenObserver()
    obs.reset_gate_state()
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    fg = {"hwnd": 7001, "exe": "code.exe", "title": "VS Code", "rect": (0, 0, 1280, 720)}
    with patch("automation.win_uia.win_uia.get_tree_elements", return_value=[]):
        scene = obs.process_frame(
            frame,
            fg_info=fg,
            cursor_pos=(400, 300),
            run_ocr_on_change=False,
            encode_webp=False,
        )
    assert scene.state_id.startswith("st_")

    svc = VisualPreflightService()

    # 1. Exact state_id & non-occluded window -> ACCEPTED
    ok_res = svc.verify_pointer_target(
        scene,
        500,
        300,
        expected_state_id=scene.state_id,
        probe_fn=lambda hwnd, x, y: Win32PreflightSnapshot(
            hwnd=hwnd, exists=True, visible=True, minimized=False, rect=(0, 0, 1280, 720), hit_root_hwnd=hwnd
        ),
    )
    assert ok_res.accepted is True and ok_res.status == PreflightErrorCode.ACCEPTED

    # 2. Stale state_id -> VISUAL_TARGET_STALE
    stale_res = svc.verify_pointer_target(scene, 500, 300, expected_state_id="st_old_000")
    assert stale_res.accepted is False and stale_res.status == PreflightErrorCode.VISUAL_TARGET_STALE

    # 3. Point outside captured window rect -> OUT_OF_BOUNDS
    oob_res = svc.verify_pointer_target(scene, 1500, 300)
    assert oob_res.accepted is False and oob_res.status == PreflightErrorCode.OUT_OF_BOUNDS

    # 4. Window moved past tolerance -> WINDOW_MOVED
    moved_res = svc.verify_pointer_target(
        scene,
        500,
        300,
        probe_fn=lambda hwnd, x, y: Win32PreflightSnapshot(
            hwnd=hwnd, exists=True, visible=True, minimized=False, rect=(120, 40, 1400, 760), hit_root_hwnd=hwnd
        ),
    )
    assert moved_res.accepted is False and moved_res.status == PreflightErrorCode.WINDOW_MOVED

    # 5. Window minimized -> WINDOW_MINIMIZED
    min_res = svc.verify_pointer_target(
        scene,
        500,
        300,
        probe_fn=lambda hwnd, x, y: Win32PreflightSnapshot(
            hwnd=hwnd, exists=True, visible=False, minimized=True, rect=(0, 0, 1280, 720), hit_root_hwnd=0
        ),
    )
    assert min_res.accepted is False and min_res.status == PreflightErrorCode.WINDOW_MINIMIZED

    # 6. Modal dialog / notification occludes point -> VISUAL_OCCLUDED
    occ_res = svc.verify_pointer_target(
        scene,
        500,
        300,
        probe_fn=lambda hwnd, x, y: Win32PreflightSnapshot(
            hwnd=hwnd, exists=True, visible=True, minimized=False, rect=(0, 0, 1280, 720), hit_root_hwnd=9999
        ),
    )
    assert occ_res.accepted is False and occ_res.status == PreflightErrorCode.VISUAL_OCCLUDED
    assert occ_res.hit_root_hwnd == 9999


def test_02_click_live_target_respects_preflight_rejection() -> None:
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=5555,
        foreground_exe="notepad.exe",
        window_title="Notepad",
        window_rect=(0, 0, 1280, 720),
        elements={1: SoMMark(1, (100, 100, 80, 30), (140, 115), "Save", "Button", 1.0, "Button")},
        label_index={"save": (140, 115)},
        state_id="st_test_5555",
        hwnd_verified_at_capture=True,
    )
    orig_scene = state_store.live_screen_scene
    state_store.update_live_scene(scene)
    clicks = []
    try:
        with (
            patch(
                "automation.visual_preflight.visual_preflight.verify_pointer_target",
                return_value=SimpleNamespace(accepted=False, status=PreflightErrorCode.VISUAL_OCCLUDED, message="Occluded by popup"),
            ),
            patch("automation.win32_input.win32_input.ballistic_move_and_click", side_effect=lambda *a, **kw: clicks.append(a) or True),
        ):
            res = vision_som.click_live_target("Save", fallback_on_demand=False)
        assert res["success"] is False
        assert clicks == []
    finally:
        state_store.update_live_scene(orig_scene)


def test_03_action_idempotency_guard_and_os_tool_replay() -> None:
    guard = ActionIdempotencyGuard(max_entries=16, default_ttl_sec=10.0)
    k = "idem_click_01"
    o1, r1 = guard.acquire(k, "write_file", {"path": "a.txt", "content": "hi"})
    assert o1 == "new" and r1 is None
    guard.complete(k, {"success": True, "message": "Wrote a.txt"})

    # Same payload -> replay without re-executing
    o2, r2 = guard.acquire(k, "write_file", {"path": "a.txt", "content": "hi"})
    assert o2 == "replay" and r2 is not None and r2["success"] is True

    # Different payload under same key -> IDEMPOTENCY_CONFLICT
    o3, r3 = guard.acquire(k, "write_file", {"path": "b.txt", "content": "hi"})
    assert o3 == "conflict" and r3 is not None and r3["error"] == "IDEMPOTENCY_CONFLICT"

    # End-to-end execute_os_tool replay verification
    calls = []
    with patch("brain.os_tools.TOOL_REGISTRY", {**TOOL_REGISTRY, "system_telemetry": lambda a: (calls.append(a), {"success": True, "cpu": 12.0})[1]}):
        u_key = f"sys_tel_{time.perf_counter_ns()}"
        first = execute_os_tool("system_telemetry", {"idempotency_key": u_key})
        second = execute_os_tool("system_telemetry", {"idempotency_key": u_key})
        conflict = execute_os_tool("system_telemetry", {"idempotency_key": u_key, "extra": 1})
    assert first["success"] is True and second["success"] is True
    assert len(calls) == 1
    assert conflict["success"] is False and conflict["error"] == "IDEMPOTENCY_CONFLICT"


def test_04_argument_repair_conservative_decoding_and_safety() -> None:
    # 1. Top-level stringified dict + stringified array inside declared list field
    args, paths, err = repair_tool_arguments(
        "hotkey_or_type",
        '{"mode": "hotkey", "keys": "[\\"ctrl\\", \\"c\\"]"}',
    )
    assert err is None
    assert "$" in paths and "$.keys" in paths
    assert args["keys"] == ["ctrl", "c"]

    # 2. Free-form content string MUST NOT be parsed as JSON dict/list
    wf_args, wf_paths, wf_err = repair_tool_arguments(
        "write_file",
        {"path": "config.json", "content": '{"keep": "as_string"}'},
    )
    assert wf_err is None
    assert wf_paths == []
    assert isinstance(wf_args["content"], str)

    # 3. Duplicate key or non-finite NaN/Inf rejected safely
    _, _, dup_err = repair_tool_arguments("read_file", '{"path": "a", "path": "b"}')
    assert dup_err == "INVALID_ARGUMENTS"
    _, _, nan_err = repair_tool_arguments("mouse_act", {"x": float("nan"), "y": 10})
    assert nan_err == "INVALID_ARGUMENTS"

    # 4. Integrated dispatch works cleanly
    with patch("automation.win32_input.win32_input.execute_keyboard", return_value={"success": True, "message": "Sent hotkey ctrl+s"}) as mock_kb:
        res = execute_os_tool("hotkey_or_type", {"mode": "hotkey", "keys": '["ctrl", "s"]'})
    assert res["success"] is True
    mock_kb.assert_called_once()
    assert mock_kb.call_args[0][0]["keys"] == ["ctrl", "s"]


def test_05_zoom_screenshot_crop_inverse_mapping_and_gui_loop() -> None:
    assert "zoom_screenshot" in TOOL_REGISTRY
    assert "zoom_screenshot" in READ_ONLY_SPECULATIVE_TOOLS

    # Create synthetic 1920x1080 capture and encode to downscaled 1280px WebP in scene
    full_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    full_bgr[300:500, 800:1200] = (0, 200, 255)
    webp = _encode_webp_bytes(full_bgr, max_width=1280, quality=85)
    scene = LiveScreenScene(
        timestamp=time.time(),
        foreground_hwnd=0,
        foreground_exe="demo.exe",
        window_title="Demo",
        window_rect=(0, 0, 1920, 1080),
        elements={},
        label_index={},
        raw_webp_bytes=webp,
        state_id="st_zoom_test",
    )
    orig_scene = state_store.live_screen_scene
    state_store.update_live_scene(scene)
    try:
        with patch("automation.win32_input.win32_input.get_screen_size", return_value=(1920, 1080)):
            z = execute_os_tool("zoom_screenshot", {"x": 800, "y": 300, "width": 400, "height": 200, "output_width": 800})
        assert z["success"] is True
        mapping = z["coordinate_mapping"]
        # Center of 800x400 zoom crop is (400, 200) -> must map back to center of (800..1200, 300..500) = (1000, 400)
        sx, sy = vision_som.map_zoom_point_to_screen(400, 200, mapping)
        assert (sx, sy) == (1000, 400)

        # Recursive zoom rejected
        z_bad = vision_som.zoom_screenshot(0, 0, 100, 100, is_zoom_crop=True)
        assert z_bad["success"] is False and z_bad["error"] == "RECURSIVE_ZOOM_FORBIDDEN"

        # GUIActionLoop executes zoom -> click and translates crop coords back to desktop pixels (1000, 400)
        loop = GUIActionLoop()
        vlm_turns = iter([
            {"a": "zoom", "x": 800, "y": 300, "w": 400, "h": 200},
            {"a": "click", "x": 512, "y": 256, "done": True},
        ])
        clicked = []
        with (
            patch("automation.win32_input.win32_input.get_screen_size", return_value=(1920, 1080)),
            patch("automation.live_screen_observer.live_screen_observer.get_or_capture_scene", return_value=scene),
            patch("automation.live_screen_observer.live_screen_observer.wait_for_scene_change", return_value=True),
            patch.object(loop, "_ask_vision_step", side_effect=lambda *a, **kw: next(vlm_turns)),
            patch("automation.win32_input.win32_input.ballistic_move_and_click", side_effect=lambda x, y, **kw: clicked.append((x, y)) or True),
        ):
            gui_res = loop.run_task("Zoom into highlighted panel and click center", max_steps=4, allow_vision_llm=True)
        assert gui_res["success"] is True
        assert "zoom:region" in gui_res["steps"]
        assert clicked == [(1000, 400)]
    finally:
        state_store.update_live_scene(orig_scene)


def test_06_step_ledger_and_completion_assessor_evidence_gate(tmp_path: Path) -> None:
    # 1. StepLedgerRenderer preserves tail/failed/evidence details while truncating old routine steps
    long_obs = "A" * 600
    traces = [
        ReActStepTrace(1, "PLAN", "old routine", "app_launch", {"app": "calc"}, True, long_obs, 5.0),
        ReActStepTrace(2, "EXEC", "verify", "read_file", {"path": "x"}, True, long_obs, 5.0),
        ReActStepTrace(3, "EXEC", "step 3", "wait", {}, True, long_obs, 5.0),
        ReActStepTrace(4, "EXEC", "step 4", "wait", {}, True, long_obs, 5.0),
        ReActStepTrace(5, "EXEC", "step 5", "wait", {}, True, long_obs, 5.0),
    ]
    rendered = StepLedgerRenderer.render_traces(traces, max_steps=6)
    assert len(rendered[0]) < 340  # Step 1 trimmed at BRIEF=240
    assert len(rendered[1]) > 500  # Step 2 (READ_VERIFY evidence) preserved up to 1200

    # 2. CompletionAssessor flags unverified mutative steps and approves verified ones
    unverified_traces = [
        ReActStepTrace(1, "EXEC", "run shell", "run_shell", {"command": "echo hi"}, True, "hi", 10.0),
    ]
    v_unv = CompletionAssessor.assess("Run command", unverified_traces, run_probes=False)
    assert v_unv.status == "unverified_mutation"
    assert v_unv.verified_after_last_mutation is False

    # 3. strict_assessor forces LLM to execute post-mutation verification before accepting done=true
    target_py = tmp_path / "verified_script.py"
    target_py.write_text("print('NOCA_OK')\n", encoding="utf-8")

    eng = AutonomousReActEngine()
    llm_replies = iter([
        json.dumps({"thought": "write file", "phase": "EXEC", "tool": "run_shell", "args": {"command": "echo ok"}, "done": True, "final_answer": "Done prematurely"}),
        json.dumps({"thought": "verify via read_file", "phase": "VERIFY", "tool": "read_file", "args": {"path": str(target_py)}, "done": True, "final_answer": "Verified cleanly, Ishu."}),
    ])
    with (
        patch("brain.react_engine.model_arbitrator.generate", side_effect=lambda *a, **kw: SimpleNamespace(provider="groq", text=next(llm_replies))),
        patch("brain.react_engine.execute_os_tool", side_effect=[{"success": True, "message": "ran shell"}, {"success": True, "content": "print('NOCA_OK')", "message": "Read file"}]),
    ):
        res = eng.run("Run shell and verify output", max_iterations=4, allow_llm=True, use_vision=False, strict_assessor=True)
    assert res.success is True
    assert any(t.tool == "assessor_gate" for t in res.traces)
    assert res.assessor_verdict is not None and res.assessor_verdict["status"] == "satisfied"


def test_07_recursive_privacy_redaction_and_audit_ledger(tmp_path: Path) -> None:
    sample = {
        "api_key": "AIzaSyFakeKeyValue1234567890abc",
        "headers": {"Cookie": "session=xyz"},
        "access_token": "secret-tok",
        "url": "https://user:supersecret@api.example.com/v1/data?token=leak123",
        "nested": [
            {"auth": "Bearer gsk_fakeGroqSecretToken9876543210abcd"},
            {"preview": "data:image/png;base64,AAAA"},
            {"safe": "Opened Notepad successfully"},
        ],
    }
    redacted = PrivacyRedactor.redact_payload(sample, extra_secrets=("CUSTOM_SECRET_999",))
    serialized = json.dumps(redacted)
    assert "AIzaSyFakeKeyValue" not in serialized
    assert "supersecret" not in serialized
    assert "leak123" not in serialized
    assert "gsk_fakeGroqSecretToken" not in serialized
    assert "AAAA" not in serialized
    assert "Opened Notepad successfully" in serialized
    assert redacted["url"] == "https://api.example.com/v1/data"

    # Cryptographic AuditLedger must redact before hashing & keep hash chain 100% valid
    ledger = AuditLedger.__new__(AuditLedger)
    ledger.db_path = tmp_path / "test_noca_audit.db"
    ledger._db_lock = __import__("threading").Lock()
    ledger._init_db()
    h = ledger.record_entry(
        event_type="TEST_TOOL",
        action_name="http_call",
        risk_tier=1,
        payload={"authorization": "Bearer TopSecretValue1234567890", "target": "ok"},
    )
    assert len(h) == 64
    valid, count, err = ledger.verify_chain_integrity()
    assert valid is True and count == 1 and err is None
    rows = ledger.get_recent_entries(limit=1)
    assert "TopSecretValue" not in json.dumps(rows[0]["payload"])
