"""
Project Ultron v4.0 - Hybrid Set-of-Mark (SoM) Grounding Engine
Fuses Windows UI Automation (UIA) tree elements with OpenCV edge contours to generate
numbered high-contrast visual badges [1]..[N] saved directly to disk-backed .webp.
"""

import gc
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

from config.settings import settings

logger = logging.getLogger("Ultron.SOMGrounding")


class SOMGroundingEngine:
    """Draws high-contrast numbered bounding badges on screens for visual grounding."""

    _instance: Optional["SOMGroundingEngine"] = None

    def __new__(cls) -> "SOMGroundingEngine":
        if cls._instance is None:
            cls._instance = super(SOMGroundingEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self.frames_dir = settings.DATA_ROOT / "runtime_cache" / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True
        logger.info("SOMGroundingEngine initialized.")

    def annotate_frame(
        self,
        base_frame_path: Path,
        candidate_elements: List[Dict[str, Any]]
    ) -> Tuple[Path, Dict[int, Dict[str, Any]]]:
        """
        Reads base .webp frame, paints numbered badges [1]..[N], writes som_<ts>.webp to SSD,
        immediately frees RAM, and returns (annotated_path, element_mapping).
        """
        img = cv2.imread(str(base_frame_path))
        if img is None:
            raise FileNotFoundError(f"Could not load base frame: {base_frame_path}")

        img_h, img_w = img.shape[:2]
        element_mapping: Dict[int, Dict[str, Any]] = {}

        # Limit to top 50 most relevant clickable elements to avoid visual clutter
        badge_idx = 1
        overlay = img.copy()

        for elem in candidate_elements[:50]:
            x, y, w, h = elem.get("rect", (0, 0, 0, 0))
            # Validate bounding box dimensions
            if w < 12 or h < 12 or w > img_w * 0.95 or h > img_h * 0.95:
                continue

            # Draw semi-transparent bounding rectangle
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 140, 255), 2)  # High-contrast orange-red

            # Calculate badge coordinates
            badge_text = f"[{badge_idx}]"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 2
            (tw, th), baseline = cv2.getTextSize(badge_text, font, font_scale, thickness)

            badge_x = max(0, x)
            badge_y = max(th + 4, y - 2)

            # Badge background pill (solid dark crimson #800000)
            cv2.rectangle(
                overlay,
                (badge_x, badge_y - th - 4),
                (badge_x + tw + 6, badge_y + baseline),
                (20, 20, 160),
                -1
            )
            # White text
            cv2.putText(
                overlay,
                badge_text,
                (badge_x + 3, badge_y - 2),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

            # Record mapping for agent actuation
            center_x = x + (w // 2)
            center_y = y + (h // 2)
            element_mapping[badge_idx] = {
                "badge_id": badge_idx,
                "center_x": center_x,
                "center_y": center_y,
                "rect": (x, y, w, h),
                "name": elem.get("name", ""),
                "control_type": elem.get("control_type", ""),
                "automation_id": elem.get("automation_id", ""),
                "uia_element": elem.get("uia_element")
            }
            badge_idx += 1

        # Alpha blend overlay onto base image
        cv2.addWeighted(overlay, 0.92, img, 0.08, 0, img)

        # Write output to disk
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        subsecond = int((time.time() % 1) * 1000000)
        out_filename = f"som_{timestamp_str}_{subsecond:06d}.webp"
        out_path = self.frames_dir / out_filename

        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_WEBP_QUALITY, 85])

        # Free memory immediately without global cyclic GC stall
        del img
        del overlay

        logger.debug("SoM frame annotated with %d marks: %s", len(element_mapping), out_path.name)
        return out_path, element_mapping


som_grounding = SOMGroundingEngine()
