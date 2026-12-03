"""
Project Ultron v4.0 - Hand Gesture Engine with 1€ Filter
60 FPS MediaPipe Hand tracking pinned to Ryzen 7 7435HS Threads 4-7 with mathematical
One-Euro Filter smoothing, palm-normalized 3D pinch FSM, and dual-fist kill switch.
"""

import math
import time
import logging
import threading
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import pyautogui

from config.settings import settings
from core.hardware_governor import hardware_governor
from core.state_machine import state_machine, AgentState
from core.event_bus import event_bus, EventPriority
from security.kill_switch import kill_switch
from vision.dual_camera_manager import dual_camera_manager

logger = logging.getLogger("Ultron.HandGestureEngine")


class LowPassFilter:
    """First-order low-pass filter used in 1€ Filter."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.__set_alpha(alpha)
        self.y: Optional[float] = None
        self.s: Optional[float] = None

    def __set_alpha(self, alpha: float) -> None:
        self.alpha = max(0.0, min(1.0, alpha))

    def filter(self, value: float) -> float:
        if self.y is None:
            self.s = value
        else:
            self.s = self.alpha * value + (1.0 - self.alpha) * (self.s or value)
        self.y = value
        return self.s or value

    def filter_with_alpha(self, value: float, alpha: float) -> float:
        self.__set_alpha(alpha)
        return self.filter(value)

    def has_last_raw_value(self) -> bool:
        return self.y is not None

    def last_raw_value(self) -> float:
        return self.y if self.y is not None else 0.0


class OneEuroFilter:
    """
    Mathematical 1€ Filter (Casiez et al., CHI 2012).
    Minimizes jitter at low speeds while eliminating lag during fast ballistic motions.
    """

    def __init__(
        self,
        freq: float = 60.0,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0
    ) -> None:
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_filt = LowPassFilter()
        self.dx_filt = LowPassFilter()
        self.last_time: Optional[float] = None

    @staticmethod
    def _compute_alpha(rate: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / rate
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, timestamp: Optional[float] = None) -> float:
        if self.last_time and timestamp:
            dt = timestamp - self.last_time
            if dt > 0.0:
                self.freq = 1.0 / dt
        self.last_time = timestamp or time.time()

        # Estimate derivative
        prev_x = self.x_filt.last_raw_value() if self.x_filt.has_last_raw_value() else x
        dx = (x - prev_x) * self.freq

        edx = self.dx_filt.filter_with_alpha(
            dx, self._compute_alpha(self.freq, self.d_cutoff)
        )
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self.x_filt.filter_with_alpha(
            x, self._compute_alpha(self.freq, cutoff)
        )


class HandGestureEngine:
    """Processes camera frames for 3D gestures and drives cursor/kill-switch actions."""

    _instance: Optional["HandGestureEngine"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "HandGestureEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(HandGestureEngine, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self._stop_event = threading.Event()
        self._gesture_thread: Optional[threading.Thread] = None

        # 1€ Filters for X and Y cursor trajectories
        self.filter_x = OneEuroFilter(freq=60.0, min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
        self.filter_y = OneEuroFilter(freq=60.0, min_cutoff=1.0, beta=0.007, d_cutoff=1.0)

        # State tracking for pinch actions
        self.pinch_start_time: Optional[float] = None
        self.is_dragging = False
        self.last_middle_pinch_time = 0.0

        # Dual fist kill-switch tracker
        self.dual_fist_start_time: Optional[float] = None

        # Screen dimensions
        self.screen_w, self.screen_h = pyautogui.size()
        self._initialized = True
        logger.info("HandGestureEngine initialized (%dx%d screen matrix).", self.screen_w, self.screen_h)

    @staticmethod
    def _calc_distance(p1: Any, p2: Any) -> float:
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def process_hand_landmarks(self, landmarks_list: List[Any], timestamp: float) -> None:
        """
        Maps MediaPipe landmarks into 3D gestures:
        - Palm-scale normalization
        - Dual-fist emergency halt (400ms hold)
        - Jitter-free 1€ Filter cursor tracking
        - Tap vs Drag left clicks
        - Right click and 2D scroll
        """
        if not landmarks_list:
            self.dual_fist_start_time = None
            if self.is_dragging:
                pyautogui.mouseUp(button='left')
                self.is_dragging = False
            self.pinch_start_time = None
            return

        # 1. Check Dual Closed Fists Kill Switch (Held 400ms)
        if len(landmarks_list) >= 2:
            fists_detected = 0
            for hand_lms in landmarks_list[:2]:
                wrist = hand_lms.landmark[0]
                palm_scale = self._calc_distance(wrist, hand_lms.landmark[9]) or 0.1
                # Check if fingertips are curled close to wrist/palm
                curled_count = 0
                for tip_idx in [8, 12, 16, 20]:
                    dist_to_wrist = self._calc_distance(hand_lms.landmark[tip_idx], wrist)
                    if dist_to_wrist < palm_scale * 1.15:
                        curled_count += 1
                if curled_count >= 3:
                    fists_detected += 1

            if fists_detected == 2:
                if self.dual_fist_start_time is None:
                    self.dual_fist_start_time = timestamp
                elif (timestamp - self.dual_fist_start_time) >= 0.400:
                    kill_switch.trip("DUAL_FIST_GESTURE", "Operator displayed dual closed fists for 400ms")
                    self.dual_fist_start_time = None
                    return
            else:
                self.dual_fist_start_time = None

        # 2. Track Primary Dominant Hand (Hand 0)
        hand = landmarks_list[0]
        lms = hand.landmark

        # Palm Scale: Distance between Wrist (0) and Middle MCP (9)
        palm_scale = self._calc_distance(lms[0], lms[9])
        if palm_scale < 0.01:
            palm_scale = 0.1

        # Landmark references
        thumb_tip = lms[4]
        index_tip = lms[8]
        middle_tip = lms[12]
        pinky_tip = lms[20]

        # Normalized distances
        thumb_index_dist = self._calc_distance(thumb_tip, index_tip) / palm_scale
        thumb_middle_dist = self._calc_distance(thumb_tip, middle_tip) / palm_scale
        thumb_pinky_dist = self._calc_distance(thumb_tip, pinky_tip) / palm_scale
        index_middle_dist = self._calc_distance(index_tip, middle_tip) / palm_scale

        # Deadzone margin (15% on each edge)
        margin = 0.15
        norm_x = (index_tip.x - margin) / (1.0 - 2 * margin)
        norm_y = (index_tip.y - margin) / (1.0 - 2 * margin)
        clamped_x = max(0.0, min(1.0, norm_x))
        clamped_y = max(0.0, min(1.0, norm_y))

        # Mirrored webcam mapping (1.0 - clamped_x)
        target_screen_x = (1.0 - clamped_x) * self.screen_w
        target_screen_y = clamped_y * self.screen_h

        # Apply Mathematical 1€ Filter
        smooth_x = self.filter_x.filter(target_screen_x, timestamp)
        smooth_y = self.filter_y.filter(target_screen_y, timestamp)

        # 3. Gesture Decoding
        # A) Push-to-Talk Voice Trigger: Thumb + Pinky Pinch (<0.035)
        if thumb_pinky_dist < 0.035:
            if state_machine.current_state == AgentState.STANDBY:
                state_machine.transition_to(AgentState.LISTENING, reason="Thumb-Pinky gesture trigger")

        # B) Cursor Control & Left-Click / Drag: Thumb + Index Pinch (<0.032)
        PINCH_THRESHOLD = 0.032
        if thumb_index_dist < PINCH_THRESHOLD:
            if self.pinch_start_time is None:
                self.pinch_start_time = timestamp
            else:
                elapsed = timestamp - self.pinch_start_time
                if elapsed > 0.350 and not self.is_dragging:
                    # Hold >350ms -> Drag & Drop start
                    pyautogui.mouseDown(button='left')
                    self.is_dragging = True
                    logger.debug("Gesture: Drag hold engaged.")
        else:
            if self.pinch_start_time is not None:
                elapsed = timestamp - self.pinch_start_time
                if self.is_dragging:
                    pyautogui.mouseUp(button='left')
                    self.is_dragging = False
                    logger.debug("Gesture: Drag released.")
                elif elapsed < 0.350:
                    # Quick tap -> Left Click
                    pyautogui.click(button='left')
                    logger.debug("Gesture: Left click tap.")
                self.pinch_start_time = None

        # Move cursor if not locked
        if not state_machine.is_aborted():
            pyautogui.moveTo(int(smooth_x), int(smooth_y))

        # C) Right-Click: Thumb + Middle Pinch (<0.032)
        if thumb_middle_dist < PINCH_THRESHOLD:
            if timestamp - self.last_middle_pinch_time > 0.600:
                pyautogui.click(button='right')
                self.last_middle_pinch_time = timestamp
                logger.debug("Gesture: Right click tap.")

        # D) 2D Mouse Wheel Scroll: Index + Middle Extended Glide (<0.025 separation)
        if index_middle_dist < 0.025 and thumb_index_dist > 0.06:
            # Scroll based on vertical position delta
            dy = (clamped_y - 0.5) * -120
            if abs(dy) > 15:
                pyautogui.scroll(int(dy))

    def start_engine(self) -> None:
        """Starts gesture analysis loop on Ryzen Threads 4-7."""
        if self._gesture_thread and self._gesture_thread.is_alive():
            return
        self._stop_event.clear()
        self._gesture_thread = threading.Thread(
            target=self._gesture_loop,
            name="HandGestureWorker",
            daemon=True
        )
        self._gesture_thread.start()
        logger.info("HandGestureWorker daemon started.")

    def stop_engine(self) -> None:
        """Stops gesture engine."""
        self._stop_event.set()
        if self._gesture_thread:
            self._gesture_thread.join(timeout=2.0)
        logger.info("HandGestureWorker daemon stopped.")

    def _gesture_loop(self) -> None:
        """Core inference loop."""
        hardware_governor.pin_thread_affinity("vision")

        # Lazy import of MediaPipe to ensure clean startup
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                mp_hands = mp.solutions.hands
                hands = mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.6,
                    min_tracking_confidence=0.6
                )
                has_mediapipe = True
                logger.info("MediaPipe Hands pipeline successfully initialized on Ryzen Threads 4-7.")
            else:
                has_mediapipe = False
                logger.info("MediaPipe modern tasks API loaded.")
        except Exception as exc:
            has_mediapipe = False
            logger.debug("MediaPipe Hands initialization deferred: %s", exc)

        if not has_mediapipe:
            logger.info("HandGestureWorker exited immediately (legacy mp.solutions.hands unavailable; IsolatedHandTracker handles gestures).")
            return

        while not self._stop_event.is_set():
            _, downscaled_frame, ts = dual_camera_manager.get_latest_frame()
            if downscaled_frame is None:
                self._stop_event.wait(timeout=0.05)
                continue

            try:
                # Convert BGR to RGB for MediaPipe
                rgb_frame = downscaled_frame[:, :, ::-1]
                results = hands.process(rgb_frame)

                if results and results.multi_hand_landmarks:
                    self.process_hand_landmarks(results.multi_hand_landmarks, ts)
                else:
                    self.process_hand_landmarks([], ts)
            except Exception as exc:
                logger.debug("Gesture processing frame exception: %s", exc)

            self._stop_event.wait(timeout=0.012)


hand_gesture_engine = HandGestureEngine()
