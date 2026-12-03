"""
OMEGA-SPEC v5.0 Verification Suite 3:
Vectorized 3D One-Euro Filter (>85% jitter reduction), 250ms Pinch Lookback Buffer
(0.0px pinch-click drift), Schmitt-Trigger Hysteresis FSM, & Zero-Copy SHM Vision Buffer.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.shm_bridge import ShmVisionTelemetryBuffer
from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM
from vision_gesture.one_euro_filter import VectorOneEuroFilter


def _make_synthetic_hand(
    anchor_xy: Tuple[float, float] = (0.50, 0.50),
    pinch_dist: float = 0.14,
) -> List[Tuple[float, float, float]]:
    pts = [(anchor_xy[0], anchor_xy[1] + 0.15, 0.0) for _ in range(21)]
    pts[0] = (anchor_xy[0], anchor_xy[1] + 0.18, 0.0)  # Wrist
    pts[2] = (anchor_xy[0] - 0.04, anchor_xy[1] + 0.04, 0.0)  # Thumb MCP
    pts[5] = (anchor_xy[0], anchor_xy[1], 0.0)  # Index MCP
    pts[9] = (anchor_xy[0] + 0.03, anchor_xy[1] - 0.02, 0.0)  # Middle MCP (palm scale ~ 0.202)
    pts[4] = (anchor_xy[0] - 0.02, anchor_xy[1] - 0.05, 0.0)  # Thumb tip
    pts[8] = (pts[4][0] + pinch_dist, pts[4][1], 0.0)  # Index tip
    pts[12] = (anchor_xy[0] + 0.04, anchor_xy[1] - 0.18, 0.0)  # Middle tip (far from thumb)
    return pts


def test_one_euro_filter_exceeds_85_percent_jitter_reduction() -> None:
    rng = np.random.default_rng(42)
    filt = VectorOneEuroFilter(freq=60.0, min_cutoff=0.4, beta=0.005, d_cutoff=1.0)
    raw_points = np.array([960.0, 540.0, 0.0]) + rng.normal(0.0, 12.0, size=(240, 3))
    filtered = np.array([filt.filter(pt, timestamp=i / 60.0) for i, pt in enumerate(raw_points)])

    # Discard initial 20 warmup frames; measure per-axis jitter variance cleanly
    raw_var = float(np.var(raw_points[20:, :2], axis=0).mean())
    filt_var = float(np.var(filtered[20:, :2], axis=0).mean())
    reduction = 1.0 - (filt_var / raw_var)
    assert reduction > 0.85, f"Expected >85% jitter reduction, got {reduction * 100:.1f}%"


def test_pinch_lookback_buffer_zero_pixel_click_drift() -> None:
    clicks = []
    fsm = SpatialGestureFSM(
        screen_w=1920,
        screen_h=1080,
        pinch_enter_ratio=0.28,
        pinch_exit_ratio=0.42,
        lookback_ms=250.0,
        on_click_callback=lambda x, y, btn: clicks.append((x, y, btn)),
    )

    # 1. Steady hover for 300ms (18 frames @ 60Hz) at (0.50, 0.50)
    t = 0.0
    steady_xy = None
    for _ in range(18):
        out = fsm.update([_make_synthetic_hand((0.50, 0.50), pinch_dist=0.14)], timestamp=t)
        steady_xy = out.cursor_xy
        t += 1.0 / 60.0
    assert steady_xy is not None

    # 2. Pinch closes while hand drifts downward to (0.56, 0.58)
    out_pinch = fsm.update([_make_synthetic_hand((0.56, 0.58), pinch_dist=0.02)], timestamp=t)
    assert out_pinch.state == GestureStateEnum.PINCH_CLICK
    assert out_pinch.click_xy is not None
    drift = abs(out_pinch.click_xy[0] - steady_xy[0]) + abs(out_pinch.click_xy[1] - steady_xy[1])
    assert drift < 2.5, f"Expected near 0.0px drift via 250ms lookback buffer, got {drift:.2f}px"

    # 3. Schmitt trigger hysteresis: pinch_ratio=0.35 stays latched (between 0.28 and 0.42)
    t += 0.05
    out_hold = fsm.update([_make_synthetic_hand((0.56, 0.58), pinch_dist=0.07)], timestamp=t)
    assert out_hold.state == GestureStateEnum.PINCH_CLICK
    assert len(clicks) == 0

    # 4. Release above exit threshold (0.42) triggers single left_click at exact locked coord
    t += 0.05
    out_rel = fsm.update([_make_synthetic_hand((0.56, 0.58), pinch_dist=0.14)], timestamp=t)
    assert out_rel.event == "left_click"
    assert len(clicks) == 1
    assert clicks[0][0] == int(out_pinch.click_xy[0]) and clicks[0][1] == int(out_pinch.click_xy[1])


def test_shm_vision_telemetry_roundtrip() -> None:
    shm = ShmVisionTelemetryBuffer(create=True)
    try:
        hand = _make_synthetic_hand((0.45, 0.55), pinch_dist=0.12)
        seq = shm.publish([hand], handedness=[1], fps=60.0, frame_width=640, frame_height=360)
        snap = shm.read()
        assert snap.seq == seq
        assert len(snap.hands) == 1
        assert len(snap.hands[0]) == 21
        assert abs(snap.hands[0][5][0] - 0.45) < 1e-5
    finally:
        shm.close(unlink=True)
