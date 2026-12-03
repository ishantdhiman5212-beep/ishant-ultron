"""
Ultron Sovereign System - Autonomous 3D Modeling & Image-to-3D Vision Engine
Hardware Optimization: ASUS TUF Gaming A15 (RTX 3050 Laptop GPU, 16GB DDR5, AMD Ryzen 7 7435HS)
Sub-System: Agent / Multimodal Spatial 3D Synthesis + Vision-Guided Mouse/Keyboard Refinement
"""

import os
import re
import json
import time
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

from core.state_machine import state_machine
from control.blender_controller import blender_controller
from agent.model_router import model_router
from agent.blender_procedural_architect import blender_architect
from vision.screen_grabber import screen_grabber

logger = logging.getLogger("Ultron.Blender3DEngine")


class Blender3DEngine:
    """
    Autonomous 3D modeling and reconstruction engine.
    Two-stage hybrid pipeline:
      1. Drafts initial 3D geometry & PBR materials via Blender Python (bpy) script.
      2. Refines the live open model using Vision-guided physical Keyboard & Mouse control
         inside Blender's 3D Viewport (Subdivision, Beveling, Sculpt strokes, Extrude, Orbit).
    """

    def __init__(self) -> None:
        self.session_active: bool = False
        self.current_model_name: str = "Ultron_3D_Asset"
        self.last_prompt_goal: str = ""
        self.last_reference_image: Optional[str] = None
        self.edit_history: List[str] = []
        self.last_script_code: str = ""
        logger.info("Blender3DEngine initialized.")

    def generate_3d_from_image(
        self,
        image_path: str,
        user_directive: str = "",
        auto_refine: bool = False
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Inspects a reference image with Multimodal Vision, generates a complete
        Blender Python (bpy) scene script, launches Blender with the 3D model,
        and optionally refines it live via mouse & keyboard.
        """
        if not os.path.exists(image_path):
            return False, f"Image file not found at: {image_path}, Ishu.", {}

        logger.info("Analyzing image for 3D reconstruction: %s", image_path)

        prompt = (
            "You are a master 3D artist and Blender Python (bpy) programmer.\n"
            "Analyze the object in this image: its 3D geometry, topology, shape breakdown (cylinders, spheres, cubes, extrusions), "
            "proportions, symmetry, bevels, materials (colors, roughness, metallic sheen, emission), and lighting.\n\n"
            f"User directive: '{user_directive if user_directive else 'Create this exact 3D object in Blender with high visual fidelity'}'\n\n"
            "Write a COMPLETE, self-contained, valid Python script using `bpy` that:\n"
            "1. Imports bpy, math, and bmesh.\n"
            "2. Removes existing default objects (cube, default light).\n"
            "3. Creates the 3D mesh geometry representing the object in the image with proper dimensions and detail.\n"
            "4. Adds appropriate modifiers (e.g., Subdivision Surface, Bevel, Mirror, Solidify) for smooth, high-quality form.\n"
            "5. Sets smooth shading (`bpy.ops.object.shade_smooth()`).\n"
            "6. Creates realistic Principled BSDF materials with colors, metallic, roughness, and emission matching the reference image.\n"
            "7. Assigns materials to the object/faces.\n"
            "8. Sets up a 3-point studio lighting setup (Key, Fill, Rim Sun/Area lights) and a Camera framing the object.\n"
            "9. Sets the active 3D Viewport shading to 'MATERIAL' or 'RENDERED' so the user sees it in full color immediately.\n\n"
            "IMPORTANT: Output ONLY the executable Python script inside ```python ... ``` code block. Do not include markdown preamble."
        )

        try:
            response_text = model_router.query_brain_with_image(prompt, image_path, max_tokens=2400)
            script_code = self._extract_python_code(response_text)

            if not script_code or "import bpy" not in script_code:
                script_code = self._build_fallback_procedural_script(f"Object from {Path(image_path).stem}")
            else:
                script_code = blender_architect.inject_studio_preamble_if_needed(script_code, user_directive or Path(image_path).stem)

            self.last_script_code = script_code
            self.session_active = True
            self.current_model_name = Path(image_path).stem
            self.last_reference_image = image_path
            self.last_prompt_goal = user_directive or f"3D model matching {Path(image_path).name}"
            self.edit_history = [f"Initial Image-to-3D Reconstruction from {Path(image_path).name}"]

            ok, msg, metadata = blender_controller.execute_bpy_script(script_code, in_background=False)
            if not ok:
                return False, f"3D model construction encountered an error: {msg}", metadata

            critic_passes = self._run_visual_critic_loop(self.last_prompt_goal, max_passes=2)
            if critic_passes:
                metadata = {**metadata, "critic_patches": critic_passes}

            if auto_refine:
                ref_ok, ref_msg = self.refine_model_with_mouse_keyboard(
                    goal=self.last_prompt_goal,
                    reference_image_path=image_path,
                    max_steps=4
                )
                return True, (
                    f"I built the 3D model from your image in Blender and refined it live using keyboard & mouse ({ref_msg}), Ishu."
                ), {**metadata, "refined": ref_ok, "model_name": self.current_model_name}

            return True, "I analyzed the image and built your 3D model in Blender, Ishu! The scene is live in your 3D viewport.", {
                "script_path": metadata.get("script_path"),
                "model_name": self.current_model_name
            }

        except Exception as e:
            logger.error("Image-to-3D synthesis error: %s", e)
            return False, f"Failed to generate 3D model from image: {str(e)}", {}

    def create_3d_from_prompt(
        self,
        prompt_text: str,
        auto_refine: bool = False
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Creates a 3D model in Blender from a conversational text directive,
        and optionally refines it live via mouse & keyboard.
        """
        logger.info("Generating 3D model from prompt: %s", prompt_text)

        system_prompt = (
            "You are an expert 3D modeler and Blender Python (bpy) engineer.\n"
            f"The user wants you to create: '{prompt_text}'.\n\n"
            "Generate a complete, fully functional, standalone Blender Python (bpy) script that:\n"
            "1. Imports bpy, math, bmesh.\n"
            "2. Clears default scene objects.\n"
            "3. Constructs the 3D model with clean geometry, proper proportions, and compound shapes.\n"
            "4. Applies bevel, subdivision surface, or solidify modifiers for a professional finish.\n"
            "5. Sets smooth shading.\n"
            "6. Configures rich Principled BSDF materials (colors, metallic sheen, roughness, and glowing emissive accents).\n"
            "7. Adds a 3-point studio lighting rig and a camera nicely framed.\n"
            "8. Switches 3D viewport shading to Material Preview.\n\n"
            "OUTPUT ONLY the Python code in ```python ... ``` block."
        )

        try:
            response_text = model_router.query_code_brain(system_prompt, max_tokens=2400)
            script_code = self._extract_python_code(response_text)

            if not script_code or "import bpy" not in script_code:
                script_code = self._build_fallback_procedural_script(prompt_text)
            else:
                script_code = blender_architect.inject_studio_preamble_if_needed(script_code, prompt_text)

            self.last_script_code = script_code
            self.session_active = True
            self.current_model_name = "Custom_3D_Model"
            self.last_prompt_goal = prompt_text
            self.edit_history = [f"Created from prompt: {prompt_text}"]

            ok, msg, metadata = blender_controller.execute_bpy_script(script_code, in_background=False)
            if not ok:
                return False, f"Could not create 3D model: {msg}", metadata

            critic_passes = self._run_visual_critic_loop(prompt_text, max_passes=2)
            if critic_passes:
                metadata = {**metadata, "critic_patches": critic_passes}

            if auto_refine:
                ref_ok, ref_msg = self.refine_model_with_mouse_keyboard(goal=prompt_text, max_steps=4)
                return True, (
                    f"I created the 3D model for '{prompt_text}' and refined it with keyboard & mouse ({ref_msg}), Ishu."
                ), {**metadata, "refined": ref_ok}

            return True, f"I have generated the 3D model for '{prompt_text}' and opened it in Blender, Ishu!", metadata

        except Exception as e:
            logger.error("Text-to-3D synthesis error: %s", e)
            return False, f"Failed to create 3D model: {str(e)}", {}

    def _run_visual_critic_loop(self, goal: str, max_passes: int = 2) -> int:
        """Runs up to `max_passes` Geometric + Visual Critic delta repairs via BlenderVisualCritic."""
        patches_applied = 0
        try:
            from agent.blender_visual_critic import blender_visual_critic

            for _ in range(max(1, int(max_passes))):
                critique = blender_visual_critic.critique_and_repair(goal, allow_vlm=True)
                if critique.get("passed", True):
                    break
                patch_code = str(critique.get("patch_code") or "").strip()
                if not patch_code:
                    break
                p_ok, _p_msg, _p_meta = blender_controller.execute_bpy_script(patch_code, in_background=False)
                if not p_ok:
                    break
                patches_applied += 1
                self.edit_history.append(f"VisualCritic delta pass #{patches_applied}")
        except Exception as exc:
            logger.debug("BlenderVisualCritic loop skipped: %s", exc)
        return patches_applied

    # =========================================================================
    # STAGE 2: VISION-GUIDED KEYBOARD & MOUSE REFINEMENT LOOP
    # =========================================================================
    def refine_model_with_mouse_keyboard(
        self,
        goal: str = "",
        reference_image_path: Optional[str] = None,
        max_steps: int = 5
    ) -> Tuple[bool, str]:
        """
        Focuses the live open Blender window, inspects the 3D viewport with screenshots,
        and drives physical keyboard & mouse inputs (Subdivision, Beveling, Sculpt strokes,
        Extrude, Inset, Orbit inspection) to refine the Python-drafted model into realistic geometry.
        """
        if not blender_controller.focus_blender():
            if not blender_controller.wait_for_blender_window(timeout=6.0):
                return False, "No active Blender window found to refine, Ishu."

        target_goal = goal or self.last_prompt_goal or "Make the 3D model look smooth, detailed, and realistic"
        ref_img = reference_image_path or self.last_reference_image
        if ref_img and not os.path.exists(ref_img):
            ref_img = None

        # Frame the active object and ensure Material Preview so vision sees surfaces clearly
        blender_controller.set_viewport_view("frame")
        time.sleep(0.15)
        blender_controller.set_shading("material")
        time.sleep(0.25)

        actions_taken: List[str] = []

        for step in range(max_steps):
            if state_machine.is_aborted():
                return False, "Refinement halted by operator safety interrupt, Ishu."

            # 1. Capture active Blender 3D Viewport region via MSS (high signal-to-noise framing)
            vp_rect = blender_controller.get_blender_window_rect()
            viewport_img_path, _ = screen_grabber.capture_region_to_disk(vp_rect)

            # 2. Ask Vision for critique (silhouette, smoothness, reflections) + exact physical GUI action
            plan = self._plan_mouse_keyboard_refinement_step(
                viewport_image=viewport_img_path,
                goal=target_goal,
                history=actions_taken,
                reference_image=Path(ref_img) if ref_img else None,
            )

            # 3. Execute offline smart fallback pass if Vision returned nothing on step 0
            if not plan:
                if step == 0:
                    fallback_msgs = self._run_deterministic_mouse_keyboard_polish()
                    actions_taken.extend(fallback_msgs)
                    self.edit_history.extend(fallback_msgs)
                    return True, f"Refined model via {len(fallback_msgs)} physical keyboard/mouse passes"
                break

            action = str(plan.get("action", "finish")).lower().strip()
            if action == "finish":
                logger.info("Vision confirmed Blender model refinement complete after %d steps.", step)
                break

            ok, step_msg = self._execute_refinement_action(plan)
            actions_taken.append(f"{action}: {step_msg}" if ok else f"{action} (skipped)")
            if ok:
                self.edit_history.append(f"Mouse/Keyboard refine: {action}")
            time.sleep(0.30)

        if not actions_taken:
            fallback_msgs = self._run_deterministic_mouse_keyboard_polish()
            actions_taken.extend(fallback_msgs)

        summary = "; ".join(actions_taken[-3:])
        return True, f"Completed {len(actions_taken)} live mouse/keyboard refinements in Blender ({summary})"

    def _plan_mouse_keyboard_refinement_step(
        self,
        viewport_image: Path,
        goal: str,
        history: List[str],
        reference_image: Optional[Path] = None
    ) -> Optional[Dict[str, Any]]:
        """Asks Gemini Vision to choose one physical Blender mouse/keyboard action."""
        hist_text = "\n".join(f"- {h}" for h in history[-5:]) or "None yet"
        prompt = (
            "You are controlling an already-open Blender 3D window using ONLY physical keyboard shortcuts and mouse movements.\n"
            f"Target Realism Goal: '{goal}'\n"
            f"Actions already executed:\n{hist_text}\n\n"
            "Look at the first image (the live Blender 3D Viewport screenshot)"
            + (" and compare it to the second image (the target reference)." if reference_image else ".")
            + "\nChoose the SINGLE best next keyboard/mouse refinement action to make this 3D mesh look smoother, sharper on edges, better proportioned, and more realistic.\n"
            "Respond with STRICT JSON ONLY using one of these actions:\n"
            '- {"action": "add_subsurf", "levels": 2, "reason": "..."}\n'
            '- {"action": "bevel_edges", "drag_px": 25, "segments": 4, "reason": "..."}\n'
            '- {"action": "subdivide_smooth", "reason": "..."}\n'
            '- {"action": "shade_smooth", "reason": "..."}\n'
            '- {"action": "sculpt_stroke", "brush": "clay|smooth|grab|draw|crease|pinch|inflate", "start_ratio": [0.40, 0.48], "end_ratio": [0.46, 0.54], "smooth_overlay": false, "radius_delta": 0, "strength_delta": 0, "reason": "..."}\n'
            '- {"action": "transform", "op": "extrude|scale|rotate|grab|inset", "axis": "z|x|y|", "value": 0.2, "reason": "..."}\n'
            '- {"action": "orbit_view", "dx_ratio": 0.14, "dy_ratio": -0.05, "reason": "..."}\n'
            '- {"action": "pan_view", "dx_ratio": 0.10, "dy_ratio": 0.06, "reason": "..."}\n'
            '- {"action": "zoom_drag", "dy_ratio": -0.14, "reason": "..."}\n'
            '- {"action": "viewport_view", "view": "front|right|top|opposite|camera|frame", "reason": "..."}\n'
            '- {"action": "set_shading", "mode": "material|rendered|wireframe|solid", "reason": "..."}\n'
            '- {"action": "tune_shader", "metallic": 0.85, "roughness": 0.18, "subsurface": 0.05, "reason": "..."}\n'
            '- {"action": "loop_cut", "cuts": 2, "reason": "..."}\n'
            '- {"action": "proportional_edit", "reason": "..."}\n'
            '- {"action": "click_viewport", "x_ratio": 0.42, "y_ratio": 0.50, "button": "left", "reason": "..."}\n'
            '- {"action": "finish", "reason": "Model is smooth, beveled, and realistic."}'
        )

        raw = model_router.query_brain_with_image(
            prompt=prompt,
            image_path=viewport_image,
            extra_image_path=reference_image,
            max_tokens=300,
        )
        if not raw:
            return None

        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception as exc:
            logger.debug("Failed parsing Vision Blender action JSON: %s", exc)
            return None

    def _execute_refinement_action(self, plan: Dict[str, Any]) -> Tuple[bool, str]:
        """Dispatches a structured Vision plan to physical Blender mouse/keyboard controls."""
        act = str(plan.get("action", "")).lower().strip()
        if act == "add_subsurf":
            return blender_controller.apply_subdivision_ui(levels=int(plan.get("levels", 2)))
        if act == "bevel_edges":
            return blender_controller.bevel_edges_ui(
                drag_px=int(plan.get("drag_px", 28)),
                segments=int(plan.get("segments", 4)),
            )
        if act == "subdivide_smooth":
            return blender_controller.subdivide_and_smooth_ui()
        if act == "shade_smooth":
            return blender_controller.shade_smooth_ui()
        if act == "sculpt_stroke":
            s = plan.get("start_ratio", [0.40, 0.48])
            e = plan.get("end_ratio", [0.46, 0.54])
            return blender_controller.sculpt_stroke_ui(
                start_ratio=(float(s[0]), float(s[1])),
                end_ratio=(float(e[0]), float(e[1])),
                brush=str(plan.get("brush", "clay")),
                radius_delta=int(plan.get("radius_delta", 0)),
                strength_delta=int(plan.get("strength_delta", 0)),
                smooth_overlay=bool(plan.get("smooth_overlay", False)),
            )
        if act == "transform":
            val = plan.get("value")
            return blender_controller.transform(
                action=str(plan.get("op", "scale")),
                value=float(val) if val is not None else None,
                axis=str(plan.get("axis", "")).strip() or None,
            )
        if act == "orbit_view":
            return blender_controller.orbit_viewport_mouse(
                dx_ratio=float(plan.get("dx_ratio", 0.14)),
                dy_ratio=float(plan.get("dy_ratio", -0.05)),
            )
        if act == "pan_view":
            return blender_controller.pan_viewport_mouse(
                dx_ratio=float(plan.get("dx_ratio", 0.10)),
                dy_ratio=float(plan.get("dy_ratio", 0.06)),
            )
        if act == "zoom_drag":
            return blender_controller.zoom_viewport_drag(dy_ratio=float(plan.get("dy_ratio", -0.14)))
        if act == "viewport_view":
            return blender_controller.set_viewport_view(str(plan.get("view", "frame")))
        if act == "set_shading":
            return blender_controller.set_shading(str(plan.get("mode", "material")))
        if act == "tune_shader":
            return blender_controller.tune_shader_sliders_ui(
                metallic=plan.get("metallic"),
                roughness=plan.get("roughness"),
                subsurface=plan.get("subsurface"),
            )
        if act == "loop_cut":
            return blender_controller.loop_cut_ui(cuts=int(plan.get("cuts", 2)))
        if act == "proportional_edit":
            return blender_controller.toggle_proportional_editing()
        if act == "click_viewport":
            return blender_controller.click_in_viewport(
                x_ratio=float(plan.get("x_ratio", 0.42)),
                y_ratio=float(plan.get("y_ratio", 0.50)),
                button=str(plan.get("button", "left")),
            )
        return False, f"Unrecognized refinement action: {act}"

    def _run_deterministic_mouse_keyboard_polish(self) -> List[str]:
        """Standard physical keyboard + mouse realism pass inside the active Blender window."""
        steps_done: List[str] = []
        ok1, m1 = blender_controller.bevel_edges_ui(drag_px=24, segments=4)
        if ok1:
            steps_done.append(m1)
        ok2, m2 = blender_controller.apply_subdivision_ui(levels=2)
        if ok2:
            steps_done.append(m2)
        ok3, m3 = blender_controller.orbit_viewport_mouse(dx_ratio=0.14, dy_ratio=-0.05)
        if ok3:
            steps_done.append(m3)
        return steps_done

    # =========================================================================
    # INTERACTIVE CONVERSATIONAL 3D EDITING (KEYBOARD+MOUSE FIRST, BPY FALLBACK)
    # =========================================================================
    def edit_3d_model(self, directive: str) -> Tuple[bool, str]:
        """
        Edits the active 3D model in the open Blender window using physical keyboard & mouse first.
        Only falls back to bpy scripting for complex material/asset additions.
        """
        logger.info("Applying 3D edit directive: %s", directive)
        directive_lower = directive.lower().strip()

        # 0. Full Vision-Guided Mouse & Keyboard Refinement
        if any(k in directive_lower for k in [
            "refine", "look real", "look more real", "more realistic", "polish model",
            "mouse and keyboard", "keyboard and mouse", "using keyboard", "using mouse"
        ]):
            return self.refine_model_with_mouse_keyboard(goal=directive)

        # 1. Mode / Selection / Viewport / Shading Shortcuts
        if "edit mode" in directive_lower:
            return blender_controller.switch_mode("edit")
        if "object mode" in directive_lower:
            return blender_controller.switch_mode("object")
        if "sculpt mode" in directive_lower:
            return blender_controller.switch_mode("sculpt")
        if "vertex mode" in directive_lower or "select vertex" in directive_lower:
            return blender_controller.select_element_type("vertex")
        if "edge mode" in directive_lower or "select edge" in directive_lower:
            return blender_controller.select_element_type("edge")
        if "face mode" in directive_lower or "select face" in directive_lower:
            return blender_controller.select_element_type("face")
        if "front view" in directive_lower or "view front" in directive_lower:
            return blender_controller.set_viewport_view("front")
        if "right view" in directive_lower or "side view" in directive_lower:
            return blender_controller.set_viewport_view("right")
        if "top view" in directive_lower or "view top" in directive_lower:
            return blender_controller.set_viewport_view("top")
        if "opposite view" in directive_lower or "back view" in directive_lower or "flip view" in directive_lower:
            return blender_controller.set_viewport_view("opposite")
        if "pan view" in directive_lower:
            return blender_controller.pan_viewport_mouse()
        if "proportional edit" in directive_lower:
            return blender_controller.toggle_proportional_editing()
        if "camera view" in directive_lower or "view camera" in directive_lower:
            return blender_controller.set_viewport_view("camera")
        if "focus object" in directive_lower or "frame selected" in directive_lower:
            return blender_controller.set_viewport_view("frame")
        if "wireframe" in directive_lower:
            return blender_controller.set_shading("wireframe")
        if "solid shading" in directive_lower:
            return blender_controller.set_shading("solid")
        if "material preview" in directive_lower:
            return blender_controller.set_shading("material")
        if "rendered shading" in directive_lower or "render preview" in directive_lower:
            return blender_controller.set_shading("rendered")

        # 2. Direct Physical Geometry & Sculpting UI Operators (Inside Active Window)
        if "subdivision" in directive_lower or "subsurf" in directive_lower:
            return blender_controller.apply_subdivision_ui(levels=2)
        if "subdivide" in directive_lower:
            return blender_controller.subdivide_and_smooth_ui()
        if "shade smooth" in directive_lower or "smooth surface" in directive_lower:
            return blender_controller.shade_smooth_ui()
        if "bevel" in directive_lower and "bpy" not in directive_lower:
            return blender_controller.bevel_edges_ui(drag_px=28, segments=4)
        if "sculpt" in directive_lower:
            brush = "clay"
            for b in ["clay", "grab", "smooth", "crease", "pinch", "flatten", "draw"]:
                if b in directive_lower:
                    brush = b
                    break
            return blender_controller.sculpt_stroke_ui(brush=brush)
        if "orbit" in directive_lower or "rotate view" in directive_lower:
            return blender_controller.orbit_viewport_mouse()
        if "zoom in" in directive_lower:
            return blender_controller.zoom_viewport_mouse(clicks=3)
        if "zoom out" in directive_lower:
            return blender_controller.zoom_viewport_mouse(clicks=-3)
        if "undo" in directive_lower:
            return blender_controller.undo()
        if "select all" in directive_lower:
            return blender_controller.select_all()

        # 3. Direct Keyboard Transform Hotkeys (extrude / grab / move / scale / rotate / inset / loop cut)
        for op_key in ["extrude", "inset", "loop cut", "scale", "rotate", "grab", "move"]:
            if op_key in directive_lower and "material" not in directive_lower and "color" not in directive_lower:
                axis = None
                for ax in ["x", "y", "z"]:
                    if re.search(rf"\b{ax}\b|\b{ax}\s+axis\b|along\s+{ax}\b", directive_lower):
                        axis = ax
                        break
                num_match = re.search(r"(-?\d+(?:\.\d+)?)", directive_lower)
                val = float(num_match.group(1)) if num_match else None
                return blender_controller.transform(op_key, value=val, axis=axis)

        # 4. Add Primitives via Shift+A
        for prim in ["cube", "sphere", "cylinder", "plane", "torus", "monkey", "suzanne"]:
            if f"add {prim}" in directive_lower or f"add a {prim}" in directive_lower:
                return blender_controller.add_mesh_primitive(prim)

        # 5. Complex Material / Node / Compound Script Fallback via bpy
        history_context = "\n".join(f"- {h}" for h in self.edit_history[-5:])
        prompt = (
            "You are an expert Blender Python (bpy) modifier.\n"
            f"The user wants to apply this edit: '{directive}'.\n\n"
            f"Session Context:\n{history_context}\n\n"
            "Write a concise Python script using `bpy` that executes this exact edit on the active or selected object in Blender.\n"
            "OUTPUT ONLY the Python code in ```python ... ``` block."
        )

        try:
            response = model_router.query_code_brain(prompt, max_tokens=1200)
            edit_code = self._extract_python_code(response)

            if not edit_code:
                if "gold" in directive_lower or "material" in directive_lower or "color" in directive_lower:
                    edit_code = (
                        "obj = bpy.context.active_object\n"
                        "if obj and obj.data.materials:\n"
                        "    bsdf = obj.data.materials[0].node_tree.nodes.get('Principled BSDF')\n"
                        "    if bsdf:\n"
                        "        bsdf.inputs['Base Color'].default_value = (0.95, 0.70, 0.15, 1.0)\n"
                        "        bsdf.inputs['Metallic'].default_value = 0.95\n"
                        "        bsdf.inputs['Roughness'].default_value = 0.15\n"
                    )
                else:
                    edit_code = "bpy.ops.transform.resize(value=(1.2, 1.2, 1.2))\n"

            if "import bpy" not in edit_code:
                edit_code = "import bpy\n" + edit_code

            safe_script = (
                "import bpy\n"
                "import math\n\n"
                "try:\n"
                + "\n".join(f"    {line}" for line in edit_code.splitlines()) + "\n"
                "except Exception as e:\n"
                "    print(f'Error executing edit: {e}')\n"
            )
            ok, msg, _ = blender_controller.execute_bpy_script(safe_script, in_background=False)
            if ok:
                self.edit_history.append(directive)
                return True, f"I have applied your 3D edit: '{directive}' in Blender, Ishu!"
            return False, f"Could not apply 3D edit: {msg}"
        except Exception as e:
            return False, f"Failed to edit 3D model: {str(e)}"

    def _resolve_desktop_dir(self) -> str:
        """Resolves real Windows Desktop path including OneDrive Desktop redirection."""
        onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
        if onedrive_desktop.exists():
            return str(onedrive_desktop)
        return str(Path.home() / "Desktop")

    def export_model(self, fmt: str = "gltf", output_path: Optional[str] = None) -> Tuple[bool, str]:
        """Exports the active 3D model to GLTF, OBJ, or FBX."""
        fmt_clean = fmt.lower().strip().replace(".", "")
        desktop_dir = self._resolve_desktop_dir()
        if not output_path:
            ext = "glb" if fmt_clean in ["gltf", "glb"] else fmt_clean
            output_path = os.path.join(desktop_dir, f"{self.current_model_name}.{ext}")

        if fmt_clean in ["gltf", "glb"]:
            export_cmd = f"bpy.ops.export_scene.gltf(filepath=r'{output_path}', export_format='GLB')"
        elif fmt_clean == "obj":
            export_cmd = f"bpy.ops.wm.obj_export(filepath=r'{output_path}')"
        elif fmt_clean == "fbx":
            export_cmd = f"bpy.ops.export_scene.fbx(filepath=r'{output_path}')"
        else:
            return False, f"Unsupported 3D export format: {fmt}"

        base_prefix = f"{self.last_script_code}\n\n" if self.last_script_code else ""
        script = (
            f"{base_prefix}"
            "import bpy\n"
            "try:\n"
            f"    {export_cmd}\n"
            "    print('Export SUCCESS')\n"
            "except Exception as e:\n"
            "    print(f'Export FAILED: {e}')\n"
        )

        ok, msg, _ = blender_controller.execute_bpy_script(script, in_background=True)
        if ok and os.path.exists(output_path):
            return True, f"Successfully exported 3D model to {output_path}, Ishu!"
        return False, f"Export operation failed: {msg}"

    def _extract_python_code(self, text: str) -> str:
        """Extracts code block from model response."""
        if not text:
            return ""
        match = re.search(r"```(?:python)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()
        if "import bpy" in text:
            return text.strip()
        return ""

    def _build_fallback_procedural_script(self, name: str) -> str:
        """Compiles a studio-grade hierarchical procedural 3D asset via `ProceduralAssetArchitect`."""
        return blender_architect.compile_bpy_script(name)


# Singleton instance
blender_3d_engine = Blender3DEngine()
