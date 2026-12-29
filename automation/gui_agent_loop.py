"""
Project Ultron OMEGA-OMNISCIENCE v10.0 - Closed-Loop Visual GUI Agent (`GUIActionLoop`)
Drives multi-step in-app UI workflows (e.g. YouTube settings, Steam tabs, Windows Settings)
using live `LiveScreenScene` elements (<95ms direct match) plus cached `raw_webp_bytes`
vision reasoning over the HTTP/2 Hydra Arbitrator, physical ballistic mouse glides,
and delta-frame verification between steps (`t = 1..6`).
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from automation.live_screen_observer import (
    LiveScreenScene,
    compute_dhash_64x64,
    hamming_distance,
    live_screen_observer,
)
from automation.ui_spatial_cache import ui_spatial_cache
from automation.vision_som import vision_som
from automation.win32_input import win32_input
from brain.model_arbitrator import model_arbitrator
from core.state_machine import state_machine
from core.telemetry import telemetry
from security.action_firewall import RiskTier, action_firewall
from security.privacy_redactor import privacy_redactor

logger = logging.getLogger("Ultron.GUIAgentLoop")

_VISION_STEP_SYS_PROMPT = (
    "GUI Vision Agent. Inspect the [ID] badges on the screenshot and the ID|Type|Text legend.\n"
    'Output strictly JSON: {"a":"click|dclick|rclick|type|key|zoom|done","id":int,"t":str,"x":int,"y":int,"w":int,"h":int}\n'
    'Example: {"a":"click","id":14} or {"a":"zoom","x":400,"y":200,"w":500,"h":300} or {"a":"done","id":0,"t":""}.'
)


_BLENDER_CAD_BLUEPRINTS: Dict[str, List[Dict[str, Any]]] = {
    "arc_reactor": [
        {"phase": "clear_scene", "op": "select_all"},
        {"op": "delete"},
        {"phase": "core_ring", "op": "f3", "cmd": "Add Torus"},
        {"op": "modal", "key": "s", "val": 1.15},
        {"op": "f3", "cmd": "Shade Smooth"},
        {"phase": "emitter_core", "op": "f3", "cmd": "Add Cylinder"},
        {"op": "modal", "key": "s", "axis": "shift+z", "val": 0.42},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.18},
        {"phase": "coils", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "val": 0.22},
        {"op": "modal", "key": "g", "axis": "x", "val": 0.95},
        {"op": "key", "key": "tab"},
        {"op": "modal", "key": "ctrl+b", "dx": 28, "wheel": 2},
        {"op": "key", "key": "tab"},
    ],
    "scifi_drone": [
        {"phase": "clear_scene", "op": "select_all"},
        {"op": "delete"},
        {"phase": "fuselage", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "y", "val": 1.8},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.35},
        {"op": "key", "key": "tab"},
        {"op": "modal", "key": "ctrl+b", "dx": 32, "wheel": 3},
        {"op": "key", "key": "tab"},
        {"phase": "rotor_wing", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 2.4},
        {"op": "modal", "key": "s", "axis": "y", "val": 0.25},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.12},
        {"phase": "optic_dome", "op": "f3", "cmd": "Add UV Sphere"},
        {"op": "modal", "key": "s", "val": 0.32},
        {"op": "modal", "key": "g", "axis": "y", "val": 1.45},
    ],
    "modern_house": [
        {"phase": "clear_scene", "op": "select_all"},
        {"op": "delete"},
        {"phase": "plinth", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 4.2},
        {"op": "modal", "key": "s", "axis": "y", "val": 3.0},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.2},
        {"phase": "ground_floor", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 3.6},
        {"op": "modal", "key": "s", "axis": "y", "val": 2.4},
        {"op": "modal", "key": "s", "axis": "z", "val": 1.25},
        {"op": "modal", "key": "g", "axis": "z", "val": 1.45},
        {"phase": "cantilever_upper", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 2.8},
        {"op": "modal", "key": "s", "axis": "y", "val": 2.8},
        {"op": "modal", "key": "s", "axis": "z", "val": 1.1},
        {"op": "modal", "key": "g", "axis": "z", "val": 3.6},
    ],
    "cyber_sword": [
        {"phase": "clear_scene", "op": "select_all"},
        {"op": "delete"},
        {"phase": "blade", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 0.18},
        {"op": "modal", "key": "s", "axis": "y", "val": 0.04},
        {"op": "modal", "key": "s", "axis": "z", "val": 2.2},
        {"op": "modal", "key": "g", "axis": "z", "val": 2.2},
        {"op": "key", "key": "tab"},
        {"op": "modal", "key": "ctrl+b", "dx": 22, "wheel": 2},
        {"op": "key", "key": "tab"},
        {"phase": "crossguard", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 0.65},
        {"op": "modal", "key": "s", "axis": "y", "val": 0.12},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.1},
        {"phase": "grip", "op": "f3", "cmd": "Add Cylinder"},
        {"op": "modal", "key": "s", "axis": "shift+z", "val": 0.07},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.45},
        {"op": "modal", "key": "g", "axis": "z", "val": -0.55},
    ],
    "robotic_arm": [
        {"phase": "clear_scene", "op": "select_all"},
        {"op": "delete"},
        {"phase": "pedestal", "op": "f3", "cmd": "Add Cylinder"},
        {"op": "modal", "key": "s", "axis": "shift+z", "val": 0.75},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.25},
        {"phase": "lower_boom", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 0.22},
        {"op": "modal", "key": "s", "axis": "y", "val": 0.22},
        {"op": "modal", "key": "s", "axis": "z", "val": 1.1},
        {"op": "modal", "key": "g", "axis": "z", "val": 1.25},
        {"op": "modal", "key": "r", "axis": "x", "val": 22},
        {"phase": "forearm", "op": "f3", "cmd": "Add Cylinder"},
        {"op": "modal", "key": "s", "axis": "shift+z", "val": 0.16},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.85},
        {"op": "modal", "key": "g", "axis": "z", "val": 2.3},
    ],
    "sports_car_chassis": [
        {"phase": "clear_scene", "op": "select_all"},
        {"op": "delete"},
        {"phase": "lower_body", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 1.05},
        {"op": "modal", "key": "s", "axis": "y", "val": 2.35},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.34},
        {"op": "key", "key": "tab"},
        {"op": "modal", "key": "ctrl+b", "dx": 28, "wheel": 3},
        {"op": "key", "key": "tab"},
        {"phase": "cockpit", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 0.76},
        {"op": "modal", "key": "s", "axis": "y", "val": 1.15},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.28},
        {"op": "modal", "key": "g", "axis": "z", "val": 0.54},
        {"phase": "rear_wing", "op": "f3", "cmd": "Add Cube"},
        {"op": "modal", "key": "s", "axis": "x", "val": 0.98},
        {"op": "modal", "key": "s", "axis": "y", "val": 0.22},
        {"op": "modal", "key": "s", "axis": "z", "val": 0.05},
        {"op": "modal", "key": "g", "axis": "y", "val": -2.15},
        {"op": "modal", "key": "g", "axis": "z", "val": 0.68},
    ],
}

_ALLOWED_CAD_OPS = frozenset(
    {"pie_view", "f3", "hotkey", "key", "modal", "box_select", "orbit", "pan", "zoom", "modifier", "select_all", "delete"}
)


class GUIActionLoop:
    """Closed-loop visual desktop GUI agent powered by LiveScreenObserver + Win32 SendInput."""

    @staticmethod
    def _extract_json(raw_text: str) -> Optional[Dict[str, Any]]:
        txt = (raw_text or "").strip()
        if not txt:
            return None
        if "```json" in txt:
            txt = txt.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in txt:
            txt = txt.split("```", 1)[1].split("```", 1)[0].strip()
        s = txt.find("{")
        e = txt.rfind("}")
        if s == -1 or e <= s:
            return None
        try:
            obj = json.loads(txt[s : e + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    @staticmethod
    def _decompose_simple_steps(goal: str) -> List[Dict[str, Any]]:
        """
        Extracts deterministic visual UI sub-goals when a prompt clearly names visible
        navigation, WhatsApp messaging, or field modification.
        """
        raw = (goal or "").strip()
        low = raw.lower()
        steps: List[Dict[str, Any]] = []

        # Pattern 1: WhatsApp / messaging workflow
        # e.g. "move the cursor and open whatsapp on my screen and then type message ishu beta to mom"
        m_wa = re.search(
            r"\bwhatsapp\b.*?\b(?:type|send|write)\s+(?:a\s+)?(?:message\s+)?(.+?)\s+to\s+([a-z0-9 _.'-]+)",
            raw,
            re.I,
        )
        if m_wa:
            msg_txt = m_wa.group(1).strip().strip("'\"")
            contact_txt = m_wa.group(2).strip().rstrip(".!?")
            steps.append({"action": "click", "target_label": "WhatsApp", "fallback_app": "whatsapp"})
            steps.append({"action": "wait", "seconds": 0.45})
            steps.append(
                {
                    "action": "click_and_write",
                    "target_label": "Search",
                    "text": contact_txt,
                    "clear_first": True,
                    "submit_key": "enter",
                }
            )
            steps.append({"action": "wait", "seconds": 0.35})
            steps.append(
                {
                    "action": "type_text",
                    "target_label": "Type a message",
                    "text": msg_txt,
                    "submit_key": "enter",
                }
            )
            return steps

        # Pattern 2: "... open/click settings ... change/set <field> to <value>"
        if re.search(r"\b(?:open|click|go\s+to)\s+settings\b", low):
            steps.append({"action": "click", "target_label": "settings"})

        m_change = re.search(
            r"\b(?:change|set|update|type|write|enter)\s+(?:the\s+)?(.+?)\s+(?:to|as)\s+([^\s,;]+)",
            raw,
            re.I,
        )
        if m_change:
            field_lbl = m_change.group(1).strip()
            val_txt = m_change.group(2).strip().rstrip(".!?")
            steps.append(
                {
                    "action": "click_and_write",
                    "target_label": field_lbl,
                    "text": val_txt,
                    "clear_first": True,
                    "submit_key": "enter",
                }
            )
        return steps

    def _try_direct_scene_step(
        self,
        step_spec: Dict[str, Any],
        scene: LiveScreenScene,
    ) -> Optional[Dict[str, Any]]:
        """Executes a single UI step directly from RAM `LiveScreenScene` in <95ms if target matches."""
        act = str(step_spec.get("action", "click")).lower()
        if act == "wait":
            time.sleep(min(2.0, float(step_spec.get("seconds", 0.35) or 0.35)))
            return {"success": True, "action": "wait", "target": "settle", "source": "live_direct"}

        lbl = str(step_spec.get("target_label", "")).strip()
        if act == "type_text":
            txt = str(step_spec.get("text", ""))
            submit_key = str(step_spec.get("submit_key", "enter"))
            resolved = vision_som._match_label_in_index(lbl, scene.label_index, min_score=75.0) if lbl else None
            if resolved is not None:
                matched_lbl, (cx, cy) = resolved
                ok = win32_input.click_clear_and_write(cx, cy, txt, clear_first=False, submit_key=submit_key)
                return {"success": ok, "action": "type_text", "target": matched_lbl, "coords": (cx, cy), "source": "live_direct"}
            ok = win32_input.type_text(txt)
            if ok and submit_key:
                win32_input.press_key(submit_key)
            return {"success": ok, "action": "type_text", "target": lbl or "focused_input", "source": "live_direct"}

        if not lbl:
            return None

        resolved = vision_som._match_label_in_index(lbl, scene.label_index, min_score=80.0)
        if resolved is None and act == "click_and_write":
            # Look for an Edit control matching field keyword (e.g. "email", "search")
            key_toks = [t for t in lbl.lower().split() if len(t) >= 3]
            for mark in scene.elements.values():
                ml = (mark.label or "").lower()
                if str(mark.control_type).lower() == "edit" and any(k in ml for k in key_toks):
                    resolved = (mark.label, mark.center)
                    break
        if resolved is None:
            fallback_app = str(step_spec.get("fallback_app", "") or "").strip()
            if fallback_app:
                from automation.app_indexer import app_indexer
                res_app = app_indexer.launch_or_focus(fallback_app)
                if res_app.get("success"):
                    return {"success": True, "action": "launch_app", "target": fallback_app, "source": "app_indexer"}
            return None

        matched_lbl, (cx, cy) = resolved
        tier, reason = action_firewall.evaluate_action("gui_" + act, matched_lbl)
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "error": reason, "message": f"Blocked: {reason}"}

        ui_spatial_cache.record(scene.foreground_exe or "desktop", matched_lbl, cx, cy, scene.window_rect)
        if act == "click_and_write":
            ok = win32_input.click_clear_and_write(
                cx,
                cy,
                str(step_spec.get("text", "")),
                clear_first=bool(step_spec.get("clear_first", True)),
                submit_key=str(step_spec.get("submit_key", "enter")),
            )
            return {"success": ok, "action": act, "target": matched_lbl, "coords": (cx, cy), "source": "live_direct"}

        ok = win32_input.ballistic_move_and_click(cx, cy, duration_ms=90)
        return {"success": ok, "action": "click", "target": matched_lbl, "coords": (cx, cy), "source": "live_direct"}

    @staticmethod
    def _ensure_scene_webp(scene: LiveScreenScene) -> Optional[bytes]:
        if scene.raw_webp_bytes:
            return scene.raw_webp_bytes
        frame_bgr = None
        try:
            frame_bgr, _ = vision_som.capture_frame_bgr()
            if scene.elements:
                encoded = vision_som.render_som_annotated_webp(frame_bgr, scene.elements, max_dim=1280, quality=78)
                if encoded:
                    return encoded
            from automation.live_screen_observer import _encode_webp_bytes

            encoded = _encode_webp_bytes(frame_bgr, max_width=1280, quality=78)
            return encoded or None
        except Exception:
            return None
        finally:
            if frame_bgr is not None:
                del frame_bgr

    def _ask_vision_step(
        self,
        goal: str,
        step_idx: int,
        max_steps: int,
        scene: LiveScreenScene,
        history: List[str],
        *,
        zoom_bytes: Optional[bytes] = None,
        zoom_note: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Token-optimized VLM step: sends annotated SoM WebP (<=1280px, q=78) or active zoom PNG crop
        plus compact CSV-style `ID|Type|Text` legend (max 40 chars/label, zero raw x/y coords).
        """
        legend_csv = live_screen_observer.format_som_csv_legend(scene, max_label_chars=40)
        hist_str = "; ".join(history[-3:]) if history else "none"
        prompt = (
            f"Goal: {goal}\n"
            f"Step {step_idx}/{max_steps} | Done: {hist_str}\n"
            + (f"Zoom Note: {zoom_note}\n" if zoom_note else "")
            + f"{legend_csv}"
        )
        img_bytes = zoom_bytes if zoom_bytes is not None else self._ensure_scene_webp(scene)
        img_mime = "image/png" if zoom_bytes is not None else "image/webp"
        resp = model_arbitrator.generate(
            prompt,
            image_bytes=img_bytes,
            image_mime=img_mime,
            system_prompt=_VISION_STEP_SYS_PROMPT,
            json_mode=True,
            max_tokens=140,
            refine_persona=False,
        )
        if resp.provider == "degraded" or not resp.text:
            return None
        return self._extract_json(resp.text)

    def _actuate_vision_plan(
        self,
        plan: Dict[str, Any],
        scene: LiveScreenScene,
        *,
        zoom_mapping: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Support both ultra-short schema {"a":..., "id":..., "t":...} and legacy schemas
        short_map = {
            "click": "click",
            "dclick": "double_click",
            "rclick": "right_click",
            "type": "click_and_write",
            "key": "hotkey",
            "done": "done",
        }
        raw_act = str(plan.get("a") or plan.get("action") or "click").strip().lower()
        act = short_map.get(raw_act, raw_act)
        target_lbl = str(plan.get("target_label", "") or "").strip()
        mark_id = int(plan.get("id") or plan.get("mark_id") or 0)
        txt_val = str(plan.get("t") if "t" in plan else (plan.get("text", "") or ""))
        cx = int(plan.get("x", 0) or 0)
        cy = int(plan.get("y", 0) or 0)
        target_w = 32

        if zoom_mapping is not None and (cx > 0 or cy > 0) and not mark_id:
            cx, cy = vision_som.map_zoom_point_to_screen(cx, cy, zoom_mapping)

        if mark_id and mark_id in getattr(scene, "id_to_rect", {}):
            cx, cy, target_w, _ = scene.id_to_rect[mark_id]
            if not target_lbl and mark_id in scene.elements:
                target_lbl = scene.elements[mark_id].label
        elif mark_id and mark_id in scene.elements:
            m = scene.elements[mark_id]
            cx, cy = m.center
            target_w = m.rect[2]
            target_lbl = target_lbl or m.label
        elif (cx == 0 and cy == 0) and target_lbl:
            hit = vision_som._match_label_in_index(target_lbl, scene.label_index, min_score=78.0)
            if hit is not None:
                target_lbl, (cx, cy) = hit

        tier, reason = action_firewall.evaluate_action("gui_" + act, target_lbl or f"{cx},{cy}")
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "message": f"Blocked by firewall: {reason}"}

        if act == "hotkey":
            keys = [str(k) for k in (plan.get("keys") or []) if str(k).strip()]
            if not keys and txt_val:
                keys = [k.strip() for k in txt_val.split("+") if k.strip()]
            ok = win32_input.send_hotkey(keys) if keys else False
            return {"success": ok, "action": "hotkey", "target": "+".join(keys)}

        if act == "scroll":
            clicks = int(plan.get("clicks", -5) or -5)
            ok = win32_input.scroll(clicks)
            return {"success": ok, "action": "scroll", "target": f"scroll({clicks})"}

        if act == "wait":
            time.sleep(0.25)
            return {"success": True, "action": "wait", "target": "settle"}

        if act == "type_text" or (raw_act == "type" and mark_id <= 0 and cx <= 0 and cy <= 0):
            submit_key = str(plan.get("submit_key", ""))
            ok = win32_input.type_text(txt_val) if txt_val else False
            if ok and submit_key:
                win32_input.press_key(submit_key)
            return {"success": ok, "action": "type_text", "target": txt_val[:30], "source": "vision_vlm"}

        if cx <= 0 and cy <= 0:
            return {"success": False, "message": f"No grounded coordinates for '{target_lbl or mark_id}'"}

        from automation.visual_preflight import visual_preflight

        pf = visual_preflight.verify_pointer_target(scene, cx, cy)
        if not pf.accepted:
            return {
                "success": False,
                "error": pf.status,
                "stale_retryable": True,
                "message": f"Visual preflight rejected ({pf.status}): {pf.message}",
            }

        if target_lbl:
            ui_spatial_cache.record(scene.foreground_exe or "desktop", target_lbl, cx, cy, scene.window_rect)

        if act == "move":
            ok = win32_input.ballistic_move(cx, cy, target_w=target_w)
            return {"success": ok, "action": "move", "target": target_lbl or f"{cx},{cy}", "coords": (cx, cy), "source": "vision_vlm"}

        if act == "drag":
            to_x = int(plan.get("to_x", cx) or cx)
            to_y = int(plan.get("to_y", cy) or cy)
            if zoom_mapping is not None and ("to_x" in plan or "to_y" in plan):
                to_x, to_y = vision_som.map_zoom_point_to_screen(to_x, to_y, zoom_mapping)
            ok = win32_input.drag_and_drop(cx, cy, to_x, to_y)
            return {"success": ok, "action": "drag", "target": f"({cx},{cy})->({to_x},{to_y})", "source": "vision_vlm"}

        # Pre-click HWND stability check during hover
        expected_hwnd = int(scene.foreground_hwnd or 0) or None

        if act == "click_and_write":
            ok = win32_input.click_clear_and_write(
                cx,
                cy,
                txt_val,
                clear_first=bool(plan.get("clear_first", True)),
                submit_key=str(plan.get("submit_key", "enter")),
            )
            return {"success": ok, "action": act, "target": target_lbl or f"[{mark_id}]", "coords": (cx, cy), "source": "vision_vlm"}

        btn = "right" if act == "right_click" else "left"
        dbl = act == "double_click"
        ok = win32_input.ballistic_move_and_click(
            cx,
            cy,
            button=btn,
            double=dbl,
            target_w=target_w,
            expected_hwnd=expected_hwnd,
        )
        return {"success": ok, "action": act, "target": target_lbl or f"[{mark_id}]", "coords": (cx, cy), "source": "vision_vlm"}

    def run_task(
        self,
        goal: str,
        *,
        max_steps: int = 8,
        allow_vision_llm: bool = True,
        steps_hint: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Executes closed-loop GUI steps `t = 1..max_steps` using `LiveScreenScene`, zoom inspection, and preflight checks."""
        t0 = time.perf_counter_ns()
        steps_cap = max(1, min(12, int(max_steps)))
        planned_queue = list(steps_hint) if steps_hint is not None else self._decompose_simple_steps(goal)
        executed_history: List[str] = []
        active_zoom_bytes: Optional[bytes] = None
        active_zoom_mapping: Optional[Dict[str, Any]] = None
        active_zoom_note: str = ""

        for step_num in range(1, steps_cap + 1):
            if state_machine.is_aborted():
                return {"success": False, "steps": executed_history, "message": "Aborted by kill-switch."}

            scene = live_screen_observer.get_or_capture_scene(max_age_sec=1.5)
            if scene.window_title and privacy_redactor.is_window_sensitive(scene.window_title):
                return {
                    "success": False,
                    "error": "PRIVACY_REDACTED",
                    "steps": executed_history,
                    "message": "Paused GUI control because a sensitive window is active, Ishu.",
                }

            step_res: Optional[Dict[str, Any]] = None
            if planned_queue:
                next_spec = planned_queue[0]
                step_res = self._try_direct_scene_step(next_spec, scene)
                if step_res is not None:
                    planned_queue.pop(0)
                    executed_history.append(f"{step_res.get('action')}:{step_res.get('target')}")
                    if not step_res.get("success", False):
                        return {"success": False, "steps": executed_history, "message": step_res.get("message", "GUI step failed.")}
                    if not planned_queue and not allow_vision_llm:
                        break
                    live_screen_observer.wait_for_scene_change(scene.timestamp, timeout_sec=0.45)
                    continue

            if not allow_vision_llm:
                break

            vision_plan = self._ask_vision_step(
                goal,
                step_num,
                steps_cap,
                scene,
                executed_history,
                zoom_bytes=active_zoom_bytes,
                zoom_note=active_zoom_note,
            )
            if vision_plan is None:
                break
            v_act = str(vision_plan.get("a") or vision_plan.get("action") or "").lower().strip()
            if (v_act == "done" or (bool(vision_plan.get("done", False)) and v_act in ("", "done", "finish", "none"))) and not planned_queue:
                ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                telemetry.record_ms("gui_agent_loop_ms", ms)
                return {
                    "success": True,
                    "steps": executed_history,
                    "duration_ms": round(ms, 2),
                    "message": str(vision_plan.get("reason") or f"Completed GUI goal '{goal}'."),
                }

            if v_act == "zoom" and active_zoom_bytes is None:
                zres = vision_som.zoom_screenshot(
                    x=int(vision_plan.get("x", 0) or 0),
                    y=int(vision_plan.get("y", 0) or 0),
                    width=int(vision_plan.get("w", vision_plan.get("width", 480)) or 480),
                    height=int(vision_plan.get("h", vision_plan.get("height", 320)) or 320),
                    output_width=int(vision_plan.get("output_width", 1024) or 1024),
                )
                if zres.get("success"):
                    active_zoom_bytes = zres.get("image_bytes")
                    active_zoom_mapping = zres.get("coordinate_mapping")
                    active_zoom_note = f"Zoomed crop {active_zoom_mapping}; return click x/y in crop pixels."
                    executed_history.append("zoom:region")
                    continue

            step_res = self._actuate_vision_plan(vision_plan, scene, zoom_mapping=active_zoom_mapping)
            active_zoom_bytes = None
            active_zoom_mapping = None
            active_zoom_note = ""
            if not step_res.get("success", False):
                if step_res.get("stale_retryable") and step_num < steps_cap:
                    executed_history.append(f"stale_retry:{step_res.get('error')}")
                    time.sleep(0.12)
                    continue
                return {"success": False, "steps": executed_history, "message": step_res.get("message", "Vision GUI step failed.")}
            executed_history.append(f"{step_res.get('action')}:{step_res.get('target')}")
            if not planned_queue and bool(vision_plan.get("done", False)):
                break
            live_screen_observer.wait_for_scene_change(scene.timestamp, timeout_sec=0.8)

        ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("gui_agent_loop_ms", ms)
        ok = len(executed_history) > 0 and not planned_queue
        return {
            "success": ok,
            "steps": executed_history,
            "duration_ms": round(ms, 2),
            "message": f"Executed {len(executed_history)} GUI step(s): {', '.join(executed_history)}" if executed_history else f"Could not resolve GUI target for '{goal}'",
        }

    def _resolve_blender_hwnd_and_center(
        self,
        hwnd: Optional[int] = None,
        viewport_center: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[int], Tuple[int, int], Tuple[int, int, int, int]]:
        target_hwnd = int(hwnd or 0) or win32_input.find_window_by_title_or_exe("blender")
        if not target_hwnd:
            fg = win32_input.get_foreground_info()
            if "blender" in (fg.get("exe") or "").lower() or "blender" in (fg.get("title") or "").lower():
                target_hwnd = int(fg.get("hwnd") or 0) or None
        rect = win32_input.get_window_rect(target_hwnd) if target_hwnd else (0, 0, 1920, 1080)
        if viewport_center is not None:
            vcx, vcy = int(viewport_center[0]), int(viewport_center[1])
        else:
            x1, y1, x2, y2 = rect
            vcx = x1 + max(120, int((x2 - x1) * 0.44))
            vcy = y1 + max(120, int((y2 - y1) * 0.48))
        return target_hwnd, (vcx, vcy), rect

    @staticmethod
    def _verify_foreground_hwnd(expected_hwnd: Optional[int]) -> bool:
        """Foreground HWND sentinel: aborts CAD execution if target window lost focus."""
        if not expected_hwnd:
            return False
        fg = win32_input.get_foreground_info()
        cur = int(fg.get("hwnd") or 0)
        return cur == int(expected_hwnd)

    def normalize_blender_workspace(
        self,
        hwnd: Optional[int] = None,
        viewport_center: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """
        Deterministically resets an active external Blender window into canonical CAD state:
        verifies foreground HWND, clears menus/modals via `Esc` x2, disables CapsLock,
        activates Object Mode via F3, and applies Scale (`Ctrl+A -> S`).
        """
        target_hwnd, (vcx, vcy), _ = self._resolve_blender_hwnd_and_center(hwnd, viewport_center)
        if not target_hwnd:
            return False
        if not self._verify_foreground_hwnd(target_hwnd):
            if not win32_input.focus_window(target_hwnd):
                return False
            time.sleep(0.060)
            if not self._verify_foreground_hwnd(target_hwnd):
                return False

        win32_input.ensure_capslock_off()
        win32_input.ballistic_move(vcx, vcy, duration_ms=35)
        win32_input.press_key("esc")
        time.sleep(0.025)
        win32_input.press_key("esc")
        time.sleep(0.030)
        win32_input.blender_f3_command("Object Mode", vcx, vcy)
        time.sleep(0.045)
        if win32_input.send_hotkey(["ctrl", "a"]):
            time.sleep(0.045)
            win32_input.press_key("s")
            time.sleep(0.035)
        return True

    @staticmethod
    def _match_blueprint_name(goal: str) -> Optional[str]:
        low = (goal or "").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "arc_reactor": ("arc_reactor", "arc reactor", "reactor"),
            "scifi_drone": ("scifi_drone", "sci_fi_drone", "sci-fi drone", "drone"),
            "modern_house": ("modern_house", "modern house", "house", "villa"),
            "cyber_sword": ("cyber_sword", "cyber sword", "sword", "katana"),
            "robotic_arm": ("robotic_arm", "robotic arm", "robot arm"),
            "sports_car_chassis": ("sports_car_chassis", "sports car", "car chassis", "supercar"),
        }
        g_lower = (goal or "").lower()
        for name, keys in aliases.items():
            if name in low or any(k in g_lower for k in keys):
                return name
        return None

    def _plan_custom_cad_macro(self, goal: str) -> List[Dict[str, Any]]:
        sys_p = (
            "Generate an external Blender 3D CAD Macro DSL JSON array (<=24 ops).\n"
            'Allowed ops: "select_all","delete","f3","modal","key","hotkey","pie_view","modifier","orbit","zoom".\n'
            'Output strictly JSON object: {"ops":[...]}.'
        )
        resp = model_arbitrator.generate(
            f"CAD goal: {goal}",
            system_prompt=sys_p,
            json_mode=True,
            max_tokens=450,
            refine_persona=False,
        )
        parsed = self._extract_json(getattr(resp, "text", "") or "")
        raw_ops = parsed.get("ops") if isinstance(parsed, dict) else None
        if not isinstance(raw_ops, list):
            return []
        return [op for op in raw_ops if isinstance(op, dict) and str(op.get("op", "")).lower() in _ALLOWED_CAD_OPS][:28]

    @staticmethod
    def _capture_viewport_crop(rect: Tuple[int, int, int, int], size: Tuple[int, int] = (512, 512)) -> Optional[np.ndarray]:
        frame_bgr, _ = vision_som.capture_frame_bgr()
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = rect
        vx1 = max(0, min(fw - 16, int(x1 + (x2 - x1) * 0.08)))
        vy1 = max(0, min(fh - 16, int(y1 + (y2 - y1) * 0.12)))
        vx2 = max(vx1 + 16, min(fw, int(x1 + (x2 - x1) * 0.80)))
        vy2 = max(vy1 + 16, min(fh, int(y1 + (y2 - y1) * 0.86)))
        crop = frame_bgr[vy1:vy2, vx1:vx2].copy()
        del frame_bgr
        try:
            import cv2

            resized = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            del crop
            return resized
        except Exception:
            return crop

    def capture_quadrant_multiview_webp(
        self,
        vcx: int,
        vcy: int,
        rect: Tuple[int, int, int, int],
        expected_hwnd: Optional[int] = None,
    ) -> bytes:
        """
        Captures Front/Right/Top/Perspective views externally via `blender_pie_view` + `middle_mouse_drag`
        into a single `1024x1024` 2x2 Quadrant Multi-View WebP (`del`ing intermediate numpy arrays).
        """
        views = [("FRONT", "front"), ("RIGHT", "right"), ("TOP", "top"), ("PERSP", "orbit")]
        tiles: List[np.ndarray] = []
        for label, mode in views:
            if expected_hwnd and not self._verify_foreground_hwnd(expected_hwnd):
                break
            if mode == "orbit":
                win32_input.blender_pie_view(vcx, vcy, "front")
                time.sleep(0.05)
                win32_input.middle_mouse_drag(vcx, vcy, vcx - 90, vcy + 65, duration=0.14)
            else:
                win32_input.blender_pie_view(vcx, vcy, mode)
            time.sleep(0.08)
            tile = self._capture_viewport_crop(rect, size=(512, 512))
            if tile is None:
                tile = np.zeros((512, 512, 3), dtype=np.uint8)
            try:
                import cv2

                cv2.rectangle(tile, (8, 8), (112, 32), (16, 16, 20), -1)
                cv2.putText(tile, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 235, 255), 1, cv2.LINE_AA)
            except Exception:
                pass
            tiles.append(tile)

        while len(tiles) < 4:
            tiles.append(np.zeros((512, 512, 3), dtype=np.uint8))

        top_row = np.hstack((tiles[0], tiles[1]))
        bot_row = np.hstack((tiles[2], tiles[3]))
        grid = np.vstack((top_row, bot_row))
        for t in tiles:
            del t
        del top_row, bot_row

        webp_bytes = b""
        try:
            import cv2

            ok, enc = cv2.imencode(".webp", grid, [int(cv2.IMWRITE_WEBP_QUALITY), 78])
            if ok:
                webp_bytes = enc.tobytes()
            del enc
        except Exception:
            pass
        finally:
            del grid
        return webp_bytes

    def _exec_cad_op(self, step: Dict[str, Any], vcx: int, vcy: int) -> bool:
        op = str(step.get("op", "")).strip().lower()
        if op == "select_all":
            return win32_input.press_key("a")
        if op == "delete":
            ok = win32_input.press_key("x")
            time.sleep(0.035)
            return ok and win32_input.press_key("d")
        if op == "pie_view":
            return win32_input.blender_pie_view(vcx, vcy, str(step.get("dir", "front")))
        if op == "f3":
            return win32_input.blender_f3_command(str(step.get("cmd", "")), vcx, vcy)
        if op == "key":
            return win32_input.press_key(str(step.get("key", "")))
        if op == "hotkey":
            keys = [str(k) for k in (step.get("keys") or []) if str(k).strip()]
            return win32_input.send_hotkey(keys) if keys else False
        if op == "modal":
            return win32_input.modal_transform_glide(
                vcx,
                vcy,
                str(step.get("key", "g")),
                dx=int(step.get("dx", 0) or 0),
                dy=int(step.get("dy", 0) or 0),
                axis=step.get("axis"),
                numeric_val=step.get("val"),
                wheel_ticks=int(step.get("wheel", 0) or 0),
                confirm=bool(step.get("confirm", True)),
            )
        if op == "box_select":
            return win32_input.box_select_drag(
                int(step.get("x1", vcx - 60)),
                int(step.get("y1", vcy - 60)),
                int(step.get("x2", vcx + 60)),
                int(step.get("y2", vcy + 60)),
                mode=str(step.get("mode", "b")),
            )
        if op == "orbit":
            return win32_input.middle_mouse_drag(
                vcx, vcy, vcx + int(step.get("dx", 80)), vcy + int(step.get("dy", -40))
            )
        if op == "pan":
            return win32_input.middle_mouse_drag(
                vcx, vcy, vcx + int(step.get("dx", 80)), vcy + int(step.get("dy", 0)), hold_shift=True
            )
        if op == "zoom":
            return win32_input.smooth_scroll(int(step.get("ticks", 3)), x=vcx, y=vcy)
        if op == "modifier":
            mod_name = str(step.get("name", "Bevel")).strip()
            return win32_input.blender_f3_command(f"Add {mod_name}", vcx, vcy)
        return False

    def execute_blender_cad_plan(
        self,
        goal: str,
        *,
        hwnd: Optional[int] = None,
        viewport_center: Optional[Tuple[int, int]] = None,
        verify_views: bool = True,
        allow_llm_plan: bool = True,
    ) -> Dict[str, Any]:
        """
        100% external OS-hardware Blender CAD Architect (`win32_input.py` ScanCodes + F3 + Pie Views).
        Verifies foreground HWND before every op, computes viewport dHash deltas, and captures a
        `1024x1024` 2x2 Quadrant Multi-View WebP for visual geometry inspection.
        """
        target_hwnd, (vcx, vcy), rect = self._resolve_blender_hwnd_and_center(hwnd, viewport_center)
        if not target_hwnd:
            return {"success": False, "error": "BLENDER_WINDOW_NOT_FOUND", "message": "Blender window not found, Ishu."}

        if not self.normalize_blender_workspace(target_hwnd, (vcx, vcy)):
            win32_input.release_all_inputs()
            return {"success": False, "error": "FOREGROUND_LOST", "message": "Could not lock Blender foreground HWND."}

        blueprint_name = self._match_blueprint_name(goal)
        ops = list(_BLENDER_CAD_BLUEPRINTS.get(blueprint_name or "", []))
        if not ops and allow_llm_plan:
            ops = self._plan_custom_cad_macro(goal)
        if not ops:
            ops = list(_BLENDER_CAD_BLUEPRINTS["scifi_drone"])
            blueprint_name = blueprint_name or "parametric_fallback"

        executed = 0
        phase_stalls = 0
        prev_hash: Optional[int] = None
        for step in ops:
            if state_machine.is_aborted() or not self._verify_foreground_hwnd(target_hwnd):
                win32_input.release_all_inputs()
                return {
                    "success": False,
                    "error": "FOREGROUND_LOST",
                    "blueprint": blueprint_name,
                    "steps_executed": executed,
                    "message": "Aborted external CAD plan because Blender lost foreground focus or kill-switch triggered.",
                }

            if step.get("phase") and prev_hash is not None:
                snap = self._capture_viewport_crop(rect, size=(256, 256))
                if snap is not None:
                    cur_hash = compute_dhash_64x64(snap)
                    del snap
                    if hamming_distance(cur_hash, prev_hash) == 0:
                        phase_stalls += 1
                        win32_input.press_key("esc")
                    prev_hash = cur_hash
            elif step.get("phase"):
                snap = self._capture_viewport_crop(rect, size=(256, 256))
                if snap is not None:
                    prev_hash = compute_dhash_64x64(snap)
                    del snap

            if self._exec_cad_op(step, vcx, vcy):
                executed += 1

        multiview_webp = b""
        vlm_critique = ""
        if verify_views and self._verify_foreground_hwnd(target_hwnd):
            multiview_webp = self.capture_quadrant_multiview_webp(vcx, vcy, rect, expected_hwnd=target_hwnd)
            if multiview_webp and allow_llm_plan:
                crit = model_arbitrator.generate(
                    f"Inspect this 2x2 Blender multiview (FRONT/RIGHT/TOP/PERSP) for '{goal}'. Confirm geometry proportions or state brief fix.",
                    image_bytes=multiview_webp,
                    image_mime="image/webp",
                    max_tokens=96,
                    refine_persona=False,
                )
                if getattr(crit, "provider", "degraded") != "degraded":
                    vlm_critique = str(getattr(crit, "text", "") or "").strip()

        return {
            "success": executed == len(ops),
            "blueprint": blueprint_name or "custom",
            "steps_executed": executed,
            "total_steps": len(ops),
            "phase_stalls": phase_stalls,
            "multiview_webp_bytes": multiview_webp,
            "vlm_critique": vlm_critique,
        }


gui_agent_loop = GUIActionLoop()
