"""
Project Ultron HYPERION-CORE v21.0 - Closed-Loop 3D Geometric & Visual Critic (`Blender3DEngine` v2)
Bridges live Blender scene graphs over SeqLock shared memory (`0 ms` disk I/O), runs a
zero-API NumPy AABB/OBB geometric pre-critic (`overlap`, `floating z_min`, `camera_clipped`),
and executes up to 2 autonomous delta-correction `bpy` passes via 2x2 composite WebP vision review.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.shm_bridge import ShmSeqLockBridge

logger = logging.getLogger("Ultron.BlenderVisualCritic")

MAX_TRACKED_OBJS = 16


class BlenderOpCode(IntEnum):
    NOP = 0
    TRANSFORM_6DOF = 1
    AIR_DIAL_MODIFIER = 2
    RAYCAST_INSPECT = 3
    BOOLEAN_CLAP_MERGE = 4
    EXTRUDE_NORMAL = 5
    UNDO_CHECKPOINT = 6


BLENDER_CMD_DTYPE = np.dtype(
    [
        ("cmd_seq", "<u8"),
        ("op_code", "<u1"),
        ("axis_mask", "<u1"),
        ("_pad0", "2u1"),
        ("delta_vec", "<3f4"),
        ("dial_deg", "<f4"),
        ("screen_xy", "<2i4"),
        ("param_val", "<f4"),
    ]
)

BLENDER_TELEMETRY_DTYPE = np.dtype(
    [
        # --- Preserved 420B HYPERION-CORE v21.0 layout ---
        ("ts_ns", "<i8"),
        ("obj_count", "<u4"),
        ("poly_count", "<u4"),
        ("non_manifold_edges", "<u4"),
        ("inverted_normals", "<u4"),
        ("min_z", "<f4"),
        ("max_z", "<f4"),
        ("camera_clipped", "<u1"),
        ("_pad", "3u1"),
        ("aabb_mins", f"<({MAX_TRACKED_OBJS},3)f4"),
        ("aabb_maxs", f"<({MAX_TRACKED_OBJS},3)f4"),
        # --- Appended 104B CHRONOS-OMEGA v35.0 3D Raycast & BVHTree fields ---
        ("hit_valid", "<u1"),
        ("_pad_ray", "3u1"),
        ("hit_obj_name", "S64"),
        ("hit_face_idx", "<i4"),
        ("hit_world_xyz", "<3f4"),
        ("hit_normal_xyz", "<3f4"),
        ("bvh_overlap_pairs", "<u4"),
        ("cutter_mask", "<u4"),
    ]
)


@dataclass
class GeometricCritiqueReport:
    passed: bool
    issues: List[str] = field(default_factory=list)
    aabb_overlap_ratio: float = 0.0
    floating_z_delta: float = 0.0
    camera_clipped: bool = False
    non_manifold_edges: int = 0
    inverted_normals: int = 0
    bvh_overlap_pairs: int = 0
    bvh_checked: bool = False
    repair_hints: List[str] = field(default_factory=list)


class BlenderCommandBridge:
    """Lock-free 60 Hz SWMR SeqLock reverse command ring (`ultron_blender_cmd_v35`) into Blender."""

    def __init__(self, shm_name: str = "ultron_blender_cmd_v35", create: bool = True) -> None:
        self.shm_name = shm_name
        self._bridge: Optional[ShmSeqLockBridge] = None
        try:
            self._bridge = ShmSeqLockBridge(
                name=shm_name,
                capacity=32,
                row_dtype=BLENDER_CMD_DTYPE,
                create=create,
            )
        except Exception as exc:
            logger.debug("BlenderCommandBridge SHM fallback: %s", exc)
            self._bridge = None
        self._last_local: Optional[np.void] = None
        self._seq: int = 0

    @property
    def is_shm_active(self) -> bool:
        return self._bridge is not None

    def send_command(
        self,
        op_code: int,
        *,
        axis_mask: int = 0,
        delta_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        dial_deg: float = 0.0,
        screen_xy: Tuple[int, int] = (0, 0),
        param_val: float = 0.0,
    ) -> int:
        self._seq += 1
        row = np.zeros((), dtype=BLENDER_CMD_DTYPE)
        row["cmd_seq"] = self._seq
        row["op_code"] = int(op_code) & 0xFF
        row["axis_mask"] = int(axis_mask) & 0xFF
        row["delta_vec"] = (float(delta_vec[0]), float(delta_vec[1]), float(delta_vec[2]))
        row["dial_deg"] = float(dial_deg)
        row["screen_xy"] = (int(screen_xy[0]), int(screen_xy[1]))
        row["param_val"] = float(param_val)
        self._last_local = row
        if self._bridge is not None:
            return self._bridge.write_row(row)
        return self._seq

    def read_latest_command(self) -> Optional[np.void]:
        if self._bridge is not None:
            _seq, row = self._bridge.read_latest()
            if row is not None:
                return row
        return self._last_local

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close(unlink=True)
            self._bridge = None


class BlenderTelemetryBridge:
    """SeqLock shared-memory bridge receiving Blender `bpy.app.timers` scene graphs (`0ms` disk I/O)."""

    def __init__(self, shm_name: str = "ultron_blender_telem_v21", create: bool = True) -> None:
        self.shm_name = shm_name
        self._bridge: Optional[ShmSeqLockBridge] = None
        try:
            self._bridge = ShmSeqLockBridge(
                name=shm_name,
                capacity=16,
                row_dtype=BLENDER_TELEMETRY_DTYPE,
                create=create,
            )
        except Exception as exc:
            logger.debug("BlenderTelemetryBridge SHM fallback: %s", exc)
            self._bridge = None
        self._last_local: Optional[np.void] = None

    def publish_scene_stats(
        self,
        *,
        aabbs: Optional[List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]] = None,
        poly_count: int = 0,
        non_manifold_edges: int = 0,
        inverted_normals: int = 0,
        camera_clipped: bool = False,
        hit_valid: bool = False,
        hit_obj_name: str = "",
        hit_face_idx: int = -1,
        hit_world_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        hit_normal_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        bvh_overlap_pairs: int = 0,
        cutter_mask: int = 0,
    ) -> int:
        row = np.zeros((), dtype=BLENDER_TELEMETRY_DTYPE)
        row["ts_ns"] = time.perf_counter_ns()
        boxes = list(aabbs or [])[:MAX_TRACKED_OBJS]
        row["obj_count"] = len(boxes)
        row["poly_count"] = int(poly_count)
        row["non_manifold_edges"] = int(non_manifold_edges)
        row["inverted_normals"] = int(inverted_normals)
        row["camera_clipped"] = 1 if camera_clipped else 0

        if boxes:
            mins = np.array([b[0] for b in boxes], dtype=np.float32)
            maxs = np.array([b[1] for b in boxes], dtype=np.float32)
            row["aabb_mins"][: len(boxes)] = mins
            row["aabb_maxs"][: len(boxes)] = maxs
            row["min_z"] = float(mins[:, 2].min())
            row["max_z"] = float(maxs[:, 2].max())

        row["hit_valid"] = 1 if hit_valid else 0
        row["hit_obj_name"] = str(hit_obj_name or "").encode("utf-8", errors="ignore")[:63]
        row["hit_face_idx"] = int(hit_face_idx)
        row["hit_world_xyz"] = (float(hit_world_xyz[0]), float(hit_world_xyz[1]), float(hit_world_xyz[2]))
        row["hit_normal_xyz"] = (float(hit_normal_xyz[0]), float(hit_normal_xyz[1]), float(hit_normal_xyz[2]))
        row["bvh_overlap_pairs"] = max(0, int(bvh_overlap_pairs))
        row["cutter_mask"] = max(0, int(cutter_mask))

        self._last_local = row
        if self._bridge is not None:
            return self._bridge.write_row(row)
        return 1

    def read_latest_stats(self) -> Optional[np.void]:
        if self._bridge is not None:
            _seq, row = self._bridge.read_latest()
            if row is not None:
                return row
        return self._last_local

    def read_latest_raycast(self) -> Optional[Dict[str, Any]]:
        """Decodes the latest 3D viewport raycast hit metadata if valid."""
        row = self.read_latest_stats()
        if row is None or int(row["hit_valid"]) == 0:
            return None
        raw_name = bytes(row["hit_obj_name"]).split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
        wxyz = row["hit_world_xyz"]
        nxyz = row["hit_normal_xyz"]
        return {
            "ts_ns": int(row["ts_ns"]),
            "hit_valid": True,
            "obj_name": raw_name,
            "face_idx": int(row["hit_face_idx"]),
            "world_xyz": (round(float(wxyz[0]), 4), round(float(wxyz[1]), 4), round(float(wxyz[2]), 4)),
            "normal_xyz": (round(float(nxyz[0]), 4), round(float(nxyz[1]), 4), round(float(nxyz[2]), 4)),
        }

    @staticmethod
    def build_bpy_timer_hook_snippet(
        shm_name: str = "ultron_blender_telem_v21",
        cmd_shm_name: str = "ultron_blender_cmd_v35",
    ) -> str:
        """Generates non-blocking `bpy.app.timers` collector + BVHTree + 3D raycast + 60 Hz SeqLock cmd bridge."""
        return (
            "import bpy, time, struct, bmesh, mathutils, numpy as np\n"
            "from multiprocessing import shared_memory as _ul_shm\n"
            "from mathutils.bvhtree import BVHTree\n"
            "from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d\n"
            f"_SHM_NAME = {shm_name!r}\n"
            f"_CMD_SHM_NAME = {cmd_shm_name!r}\n"
            "_UL_HDR_STRUCT = struct.Struct('<QQIIqII')\n"
            "_UL_TELEM_STRUCT = struct.Struct('<qIIIIffB3x48f48fB3x64si3f3fII')\n"
            "_UL_CMD_STRUCT = struct.Struct('<QBB2x3ff2if')\n"
            "_ul_state = {'telem': None, 'cmd': None, 'last_cmd_seq': 0, 'last_telem_t': 0.0}\n"
            "def _ul_open_shm(name, cap, payload_bytes):\n"
            "    try:\n"
            "        return _ul_shm.SharedMemory(name=name, create=False)\n"
            "    except FileNotFoundError:\n"
            "        try:\n"
            "            s = _ul_shm.SharedMemory(name=name, create=True, size=40 + cap * payload_bytes)\n"
            "            _UL_HDR_STRUCT.pack_into(s.buf, 0, 0, 0, cap, payload_bytes, time.perf_counter_ns(), 0, 0)\n"
            "            return s\n"
            "        except Exception:\n"
            "            return None\n"
            "    except Exception:\n"
            "        return None\n"
            "def _ul_apply_cmd(op_code, axis_mask, dvec, dial_deg, sxy, param_val):\n"
            "    obj = getattr(bpy.context, 'active_object', None)\n"
            "    if op_code == 6:\n"
            "        try: bpy.ops.ed.undo()\n"
            "        except Exception: pass\n"
            "        return\n"
            "    if op_code == 4:\n"
            "        try:\n"
            "            if param_val > 0.0 and obj is not None and obj.type == 'MESH':\n"
            "                obj.data.remesh_voxel_size = max(0.01, min(0.5, float(param_val)))\n"
            "                bpy.ops.object.voxel_remesh()\n"
            "            elif len(getattr(bpy.context, 'selected_objects', [])) >= 2:\n"
            "                bpy.ops.object.join()\n"
            "        except Exception: pass\n"
            "        return\n"
            "    if op_code == 3:\n"
            "        try:\n"
            "            scr = getattr(bpy.context, 'screen', None)\n"
            "            if scr:\n"
            "                for area in scr.areas:\n"
            "                    if area.type == 'VIEW_3D':\n"
            "                        reg = next((r for r in area.regions if r.type == 'WINDOW'), None)\n"
            "                        rv3d = area.spaces.active.region_3d if area.spaces.active else None\n"
            "                        if reg and rv3d:\n"
            "                            orig = region_2d_to_origin_3d(reg, rv3d, sxy)\n"
            "                            vec = region_2d_to_vector_3d(reg, rv3d, sxy)\n"
            "                            hit, loc, norm, fidx, hit_obj, _mat = bpy.context.scene.ray_cast(bpy.context.evaluated_depsgraph_get(), orig, vec)\n"
            "                            if hit and hit_obj is not None:\n"
            "                                bpy.context.view_layer.objects.active = hit_obj\n"
            "                                _ul_state['last_ray'] = (1, hit_obj.name, int(fidx), tuple(loc), tuple(norm))\n"
            "                        break\n"
            "        except Exception: pass\n"
            "        return\n"
            "    if obj is None:\n"
            "        return\n"
            "    if op_code == 1:\n"
            "        obj.location.x += float(dvec[0])\n"
            "        obj.location.y += float(dvec[1])\n"
            "        obj.location.z += float(dvec[2])\n"
            "        if abs(param_val) > 1e-5:\n"
            "            s = max(0.1, 1.0 + float(param_val))\n"
            "            obj.scale = (obj.scale.x * s, obj.scale.y * s, obj.scale.z * s)\n"
            "    elif op_code == 2:\n"
            "        for mod in getattr(obj, 'modifiers', []):\n"
            "            if mod.type == 'BEVEL':\n"
            "                mod.width = max(0.001, float(mod.width) + float(dial_deg) * 0.0005)\n"
            "            elif mod.type == 'SOLIDIFY':\n"
            "                mod.thickness = max(0.005, float(mod.thickness) + float(dial_deg) * 0.001)\n"
            "    elif op_code == 5 and obj.type == 'MESH':\n"
            "        try:\n"
            "            bm = bmesh.new(); bm.from_mesh(obj.data)\n"
            "            bm.faces.ensure_lookup_table()\n"
            "            sel = [f for f in bm.faces if f.select] or (bm.faces[:1] if len(bm.faces) else [])\n"
            "            if sel:\n"
            "                res = bmesh.ops.extrude_face_region(bm, geom=sel)\n"
            "                verts = [g for g in res.get('geom', []) if isinstance(g, bmesh.types.BMVert)]\n"
            "                nrm = sel[0].normal * (float(param_val) if abs(param_val) > 1e-5 else 0.1)\n"
            "                bmesh.ops.translate(bm, verts=verts, vec=nrm)\n"
            "                bm.normal_update(); bm.to_mesh(obj.data)\n"
            "            bm.free()\n"
            "        except Exception: pass\n"
            "def _ultron_scene_timer():\n"
            "    try:\n"
            "        if _ul_state['cmd'] is None:\n"
            "            _ul_state['cmd'] = _ul_open_shm(_CMD_SHM_NAME, 32, 40)\n"
            "        cmd_shm = _ul_state['cmd']\n"
            "        if cmd_shm is not None:\n"
            "            seq1, w_idx, cap, _rb, _ts, _fl, _pd = _UL_HDR_STRUCT.unpack_from(cmd_shm.buf, 0)\n"
            "            if (seq1 & 1) == 0 and w_idx > 0:\n"
            "                slot = (int(w_idx) - 1) % int(cap)\n"
            "                raw_c = _UL_CMD_STRUCT.unpack_from(cmd_shm.buf, 40 + slot * 40)\n"
            "                seq2 = _UL_HDR_STRUCT.unpack_from(cmd_shm.buf, 0)[0]\n"
            "                if seq1 == seq2 and raw_c[0] > _ul_state['last_cmd_seq']:\n"
            "                    _ul_state['last_cmd_seq'] = int(raw_c[0])\n"
            "                    _ul_apply_cmd(int(raw_c[1]), int(raw_c[2]), (raw_c[3], raw_c[4], raw_c[5]), raw_c[6], (raw_c[7], raw_c[8]), raw_c[9])\n"
            "        now = time.perf_counter()\n"
            "        if now - _ul_state['last_telem_t'] >= 0.15:\n"
            "            _ul_state['last_telem_t'] = now\n"
            "            if _ul_state['telem'] is None:\n"
            "                _ul_state['telem'] = _ul_open_shm(_SHM_NAME, 16, 524)\n"
            "            t_shm = _ul_state['telem']\n"
            "            all_meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render]\n"
            "            objs = [o for o in all_meshes if not o.get('_ultron_cutter')]\n"
            "            bvh_pairs = 0\n"
            "            trees = []\n"
            "            non_man = 0\n"
            "            inv_norm = 0\n"
            "            poly_cnt = 0\n"
            "            mins_flat = [0.0] * 48\n"
            "            maxs_flat = [0.0] * 48\n"
            "            min_z, max_z, has_z = 0.0, 0.0, False\n"
            "            cutter_mask = 0\n"
            "            for idx, o in enumerate(all_meshes[:16]):\n"
            "                if o.get('_ultron_cutter'):\n"
            "                    cutter_mask |= (1 << idx)\n"
            "                poly_cnt += len(o.data.polygons)\n"
            "                pts = [o.matrix_world @ mathutils.Vector(c) for c in o.bound_box]\n"
            "                bx0, by0, bz0 = min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)\n"
            "                bx1, by1, bz1 = max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)\n"
            "                mins_flat[idx * 3: idx * 3 + 3] = [bx0, by0, bz0]\n"
            "                maxs_flat[idx * 3: idx * 3 + 3] = [bx1, by1, bz1]\n"
            "                if not o.get('_ultron_cutter'):\n"
            "                    min_z = bz0 if not has_z else min(min_z, bz0)\n"
            "                    max_z = bz1 if not has_z else max(max_z, bz1)\n"
            "                    has_z = True\n"
            "            for o in objs[:24]:\n"
            "                bm = bmesh.new()\n"
            "                bm.from_mesh(o.data)\n"
            "                bm.transform(o.matrix_world)\n"
            "                non_man += sum(1 for e in bm.edges if not e.is_manifold)\n"
            "                trees.append((o.name, BVHTree.FromBMesh(bm)))\n"
            "                bm.free()\n"
            "            for i in range(len(trees)):\n"
            "                for j in range(i + 1, len(trees)):\n"
            "                    if trees[i][1].overlap(trees[j][1]):\n"
            "                        bvh_pairs += 1\n"
            "            ray = _ul_state.get('last_ray', (0, '', -1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))\n"
            "            if t_shm is not None:\n"
            "                seq, w_idx, cap, rb, _ts, _fl, _pd = _UL_HDR_STRUCT.unpack_from(t_shm.buf, 0)\n"
            "                seq_odd = (int(seq) + 1) | 1\n"
            "                seq_even = seq_odd + 1\n"
            "                slot = int(w_idx) % int(cap)\n"
            "                ts_ns = time.perf_counter_ns()\n"
            "                _UL_HDR_STRUCT.pack_into(t_shm.buf, 0, seq_odd, w_idx, cap, rb, ts_ns, 0, 0)\n"
            "                _UL_TELEM_STRUCT.pack_into(\n"
            "                    t_shm.buf, 40 + slot * 524,\n"
            "                    ts_ns, min(16, len(all_meshes)), poly_cnt, non_man, inv_norm,\n"
            "                    float(min_z), float(max_z), 0,\n"
            "                    *mins_flat, *maxs_flat,\n"
            "                    int(ray[0]), ray[1].encode('utf-8', 'ignore')[:63], int(ray[2]),\n"
            "                    *ray[3], *ray[4], int(bvh_pairs), int(cutter_mask),\n"
            "                )\n"
            "                _UL_HDR_STRUCT.pack_into(t_shm.buf, 0, seq_even, int(w_idx) + 1, cap, rb, ts_ns, 0, 0)\n"
            "    except Exception:\n"
            "        pass\n"
            "    return 0.016\n"
            "if not bpy.app.timers.is_registered(_ultron_scene_timer):\n"
            "    bpy.app.timers.register(_ultron_scene_timer, first_interval=0.016)\n"
        )

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close(unlink=True)
            self._bridge = None


class GeometricPreCritic:
    """Zero-API NumPy AABB + exact BVHTree mesh-overlap, boolean-cutter exemption, floating Z & manifold validator."""

    @staticmethod
    def evaluate(
        stats_row: Any,
        *,
        ground_z: float = 0.0,
        epsilon: float = 0.05,
        bvh_checked: Optional[bool] = None,
    ) -> GeometricCritiqueReport:
        if stats_row is None:
            return GeometricCritiqueReport(passed=True)

        n = int(stats_row["obj_count"])
        non_man = int(stats_row["non_manifold_edges"])
        inv_norm = int(stats_row["inverted_normals"])
        cam_clip = bool(int(stats_row["camera_clipped"]))
        min_z = float(stats_row["min_z"])
        bvh_pairs = int(stats_row["bvh_overlap_pairs"]) if "bvh_overlap_pairs" in stats_row.dtype.names else 0
        cutter_mask = int(stats_row["cutter_mask"]) if "cutter_mask" in stats_row.dtype.names else 0
        use_bvh = bool(bvh_checked) if bvh_checked is not None else (bvh_pairs > 0)

        issues: List[str] = []
        hints: List[str] = []
        max_overlap = 0.0

        if n >= 2:
            mins = np.asarray(stats_row["aabb_mins"][:n], dtype=np.float32)
            maxs = np.asarray(stats_row["aabb_maxs"][:n], dtype=np.float32)
            vols = np.maximum(1e-6, np.prod(np.maximum(0.0, maxs - mins), axis=1))
            for i in range(n):
                if cutter_mask & (1 << i):
                    continue
                for j in range(i + 1, n):
                    if cutter_mask & (1 << j):
                        continue
                    ov_dims = np.maximum(0.0, np.minimum(maxs[i], maxs[j]) - np.maximum(mins[i], mins[j]))
                    ov_vol = float(np.prod(ov_dims))
                    if ov_vol > 0.0:
                        ratio = ov_vol / float(min(vols[i], vols[j]))
                        if ratio > max_overlap:
                            max_overlap = ratio
            if use_bvh:
                if bvh_pairs > 0:
                    issues.append(f"BVHTree mesh overlap pairs={bvh_pairs}")
                    hints.append("Separate intersecting mesh faces along dominant axis.")
            elif max_overlap > 0.25:
                issues.append(f"AABB intersection overlap={max_overlap:.2f}")
                hints.append("Separate overlapping mesh bounds along dominant axis.")

        floating_delta = max(0.0, min_z - (ground_z + epsilon)) if n > 0 else 0.0
        if floating_delta > 0.15:
            issues.append(f"Floating base geometry (z_min={min_z:.2f} > {ground_z + epsilon:.2f})")
            hints.append(f"Translate root mesh Z by -{floating_delta:.3f} to seat on ground plane.")

        if cam_clip:
            issues.append("Camera frustum clipping active geometry")
            hints.append("Pull active camera back and align Track-To constraint onto scene center.")
        if non_man > 0:
            issues.append(f"{non_man} non-manifold edges detected")
            hints.append("Run bmesh remove_doubles + solidify/recalculate normals.")
        if inv_norm > 0:
            issues.append(f"{inv_norm} inverted face normals")
            hints.append("Execute `bpy.ops.mesh.normals_make_consistent(inside=False)`.")

        return GeometricCritiqueReport(
            passed=(len(issues) == 0),
            issues=issues,
            aabb_overlap_ratio=round(max_overlap, 3),
            floating_z_delta=round(floating_delta, 3),
            camera_clipped=cam_clip,
            non_manifold_edges=non_man,
            inverted_normals=inv_norm,
            bvh_overlap_pairs=bvh_pairs,
            bvh_checked=use_bvh,
            repair_hints=hints,
        )


class BlenderVisualCritic:
    """Combines NumPy `GeometricPreCritic` with 2x2 composite WebP vision inspection (max 2 delta passes)."""

    def __init__(self, telemetry_bridge: Optional[BlenderTelemetryBridge] = None) -> None:
        self.telemetry = telemetry_bridge or BlenderTelemetryBridge(create=True)

    @staticmethod
    def compose_2x2_viewport_webp(quads: List[np.ndarray], size_each: int = 512) -> Optional[bytes]:
        """Stacks 4 viewport renders (Front|Right / Top|Camera) into a single WebP byte frame (CPU-only)."""
        if not quads or len(quads) < 4:
            return None
        try:
            import cv2

            resized = [cv2.resize(q[:, :, :3], (size_each, size_each), interpolation=cv2.INTER_AREA) for q in quads[:4]]
            top = np.hstack((resized[0], resized[1]))
            bot = np.hstack((resized[2], resized[3]))
            grid = np.vstack((top, bot))
            ok, enc = cv2.imencode(".webp", grid, [int(cv2.IMWRITE_WEBP_QUALITY), 72])
            del top, bot, grid
            return bytes(enc.tobytes()) if ok else None
        except Exception as exc:
            logger.debug("2x2 WebP compose error: %s", exc)
            return None

    def critique_and_repair(
        self,
        goal: str,
        *,
        composite_webp: Optional[bytes] = None,
        allow_vlm: bool = True,
    ) -> Dict[str, Any]:
        stats = self.telemetry.read_latest_stats()
        geo = GeometricPreCritic.evaluate(stats)
        vlm_patch_code = ""

        if (not geo.passed or composite_webp is not None) and allow_vlm:
            try:
                from brain.model_arbitrator import model_arbitrator

                prompt = (
                    f"3D Build Goal: {goal}\n"
                    f"Geometric Critic Issues: {geo.issues or ['None']}\n"
                    f"Repair Hints: {geo.repair_hints or ['Verify silhouette & framing']}\n"
                    "If geometry/framing needs adjustment, output ONLY concise `bpy` Python delta code fixing it; "
                    "otherwise output exactly `APPROVED`."
                )
                resp = model_arbitrator.generate(
                    prompt,
                    image_bytes=composite_webp,
                    image_mime="image/webp",
                    max_tokens=420,
                    refine_persona=False,
                )
                txt = (resp.text or "").strip()
                if txt and "APPROVED" not in txt.upper() and ("import bpy" in txt or "bpy." in txt):
                    vlm_patch_code = txt
            except Exception as exc:
                logger.debug("Visual critic VLM step skipped: %s", exc)

        return {
            "passed": geo.passed and not bool(vlm_patch_code),
            "geometric": geo,
            "patch_code": vlm_patch_code,
            "telemetry_stats": stats,
        }


blender_telemetry_bridge = BlenderTelemetryBridge(create=True)
blender_command_bridge = BlenderCommandBridge(create=True)
blender_visual_critic = BlenderVisualCritic(blender_telemetry_bridge)
