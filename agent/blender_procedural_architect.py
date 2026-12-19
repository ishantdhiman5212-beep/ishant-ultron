"""
Project Ultron CHRONOS-OMEGA v35.0 - Studio-Grade Procedural 3D Asset & PBR Shader Architect
Provides hierarchical scene-graph compilation, non-destructive studio modifier stacks
(MIRROR -> SOLIDIFY -> BOOLEAN -> BEVEL -> WEIGHTED_NORMAL), procedural BMesh/Curve
primitives, procedural ShaderNodeTree generators (0 external textures), and bounding-sphere
3-point studio camera/light rigs. Runs 100% on CPU/DDR5 RAM (0 MB VRAM in Ultron).
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

STUDIO_MODIFIER_ORDER: Tuple[str, ...] = (
    "MIRROR",
    "SOLIDIFY",
    "BOOLEAN",
    "BEVEL",
    "WEIGHTED_NORMAL",
    "SUBSURF",
    "ARRAY",
)


@dataclass
class ModifierSpec:
    mod_type: str
    name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.mod_type = str(self.mod_type).upper().strip()
        if not self.name:
            self.name = f"Ultron_{self.mod_type.title()}"


@dataclass
class ComponentNode:
    name: str
    tier: str  # "root" | "hull" | "subassembly" | "detail" | "cutter"
    primitive: str  # "chamfered_hull" | "panel_inset" | "cable_bundle" | "radial_array" | "floorplan"
    parent: Optional[str] = None
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    material_preset: str = "ANODIZED_TITANIUM_WEAR"
    modifiers: List[ModifierSpec] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneGraphBlueprint:
    prompt: str
    root_name: str
    category: str
    components: List[ComponentNode] = field(default_factory=list)
    aabbs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = field(default_factory=list)


def order_modifier_specs(specs: Sequence[ModifierSpec]) -> List[ModifierSpec]:
    """Deterministically orders modifiers into studio non-destructive hard-surface order."""
    rank = {m: idx for idx, m in enumerate(STUDIO_MODIFIER_ORDER)}
    return sorted(specs, key=lambda s: rank.get(s.mod_type, 999))


def default_hard_surface_stack(
    *,
    mirror_x: bool = True,
    solidify_thickness: Optional[float] = None,
    cutter_name: Optional[str] = None,
    bevel_width: float = 0.015,
    subsurf_levels: int = 0,
) -> List[ModifierSpec]:
    """Builds canonical `MIRROR -> SOLIDIFY -> BOOLEAN -> BEVEL -> WEIGHTED_NORMAL` stack."""
    specs: List[ModifierSpec] = []
    if mirror_x:
        specs.append(
            ModifierSpec(
                "MIRROR",
                params={"use_axis": (True, False, False), "use_clip": True, "merge_threshold": 0.0001},
            )
        )
    if solidify_thickness is not None and solidify_thickness > 0.0:
        specs.append(
            ModifierSpec(
                "SOLIDIFY",
                params={"thickness": float(solidify_thickness), "use_even_offset": True},
            )
        )
    if cutter_name:
        specs.append(
            ModifierSpec(
                "BOOLEAN",
                params={"operation": "DIFFERENCE", "solver": "EXACT", "cutter": cutter_name},
            )
        )
    specs.append(
        ModifierSpec(
            "BEVEL",
            params={
                "width": float(bevel_width),
                "segments": 3,
                "limit_method": "ANGLE",
                "angle_limit": 0.523599,
                "harden_normals": True,
            },
        )
    )
    specs.append(ModifierSpec("WEIGHTED_NORMAL", params={"keep_sharp": True}))
    if subsurf_levels > 0:
        specs.append(ModifierSpec("SUBSURF", params={"levels": int(subsurf_levels), "render_levels": int(subsurf_levels) + 1}))
    return order_modifier_specs(specs)


class PBRShaderForge:
    """Synthesizes zero-texture procedural `ShaderNodeTree` blueprints and `bpy` generator code."""

    PRESETS: Dict[str, Dict[str, Any]] = {
        "ANODIZED_TITANIUM_WEAR": {
            "base_color": (0.24, 0.27, 0.31, 1.0),
            "edge_color": (0.58, 0.62, 0.68, 1.0),
            "metallic": 0.92,
            "roughness": 0.28,
            "noise_scale": 45.0,
            "noise_detail": 8.0,
            "bump_strength": 0.14,
            "use_pointiness_wear": True,
        },
        "BRUSHED_CARBON_FIBER": {
            "base_color": (0.045, 0.048, 0.055, 1.0),
            "edge_color": (0.12, 0.13, 0.15, 1.0),
            "metallic": 0.15,
            "roughness": 0.34,
            "noise_scale": 120.0,
            "anisotropic_scale": (18.0, 2.0, 18.0),
            "bump_strength": 0.22,
            "use_pointiness_wear": False,
        },
        "ARCHITECTURAL_CONCRETE_PBR": {
            "base_color": (0.46, 0.45, 0.43, 1.0),
            "edge_color": (0.56, 0.54, 0.51, 1.0),
            "metallic": 0.0,
            "roughness": 0.78,
            "noise_scale": 22.0,
            "noise_detail": 10.0,
            "bump_strength": 0.35,
            "use_pointiness_wear": True,
        },
        "FROSTED_ARCH_GLASS": {
            "base_color": (0.86, 0.94, 0.98, 1.0),
            "metallic": 0.0,
            "roughness": 0.08,
            "transmission": 1.0,
            "ior": 1.52,
            "noise_scale": 35.0,
            "bump_strength": 0.04,
        },
        "NEON_PLASMA_EMISSION": {
            "base_color": (0.05, 0.88, 1.0, 1.0),
            "core_color": (0.85, 0.98, 1.0, 1.0),
            "emission_strength": 8.5,
            "fresnel_ior": 1.45,
            "roughness": 0.12,
        },
        "GOLD_CIRCUIT_TRACE": {
            "base_color": (0.95, 0.68, 0.14, 1.0),
            "edge_color": (1.0, 0.82, 0.36, 1.0),
            "metallic": 0.96,
            "roughness": 0.18,
            "noise_scale": 60.0,
            "bump_strength": 0.10,
            "use_pointiness_wear": True,
        },
    }

    @classmethod
    def build_node_graph_spec(cls, preset_name: str) -> Dict[str, Any]:
        """Returns deterministic ShaderNode topology for validation and code synthesis."""
        key = str(preset_name or "ANODIZED_TITANIUM_WEAR").upper().strip()
        cfg = cls.PRESETS.get(key, cls.PRESETS["ANODIZED_TITANIUM_WEAR"])
        nodes: List[str] = ["ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled"]
        links: List[Tuple[str, str]] = [("Principled BSDF", "Material Output")]

        if key == "NEON_PLASMA_EMISSION":
            nodes.extend(["ShaderNodeFresnel", "ShaderNodeValToRGB", "ShaderNodeEmission"])
            links.extend([
                ("Fresnel", "ColorRamp"),
                ("ColorRamp", "Emission"),
                ("Emission", "Material Output"),
            ])
        else:
            nodes.extend(["ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeBump"])
            links.extend([
                ("TexCoord:Object", "Mapping"),
                ("Mapping", "NoiseTexture"),
                ("NoiseTexture", "ColorRamp"),
                ("ColorRamp", "Principled BSDF:Roughness"),
                ("NoiseTexture", "Bump:Height"),
                ("Bump", "Principled BSDF:Normal"),
            ])
            if cfg.get("use_pointiness_wear"):
                nodes.extend(["ShaderNodeNewGeometry", "ShaderNodeMixRGB"])
                links.append(("Geometry:Pointiness", "MixRGB:BaseColor"))
        return {"preset": key, "config": dict(cfg), "nodes": nodes, "links": links}

    @classmethod
    def generate_bpy_library_code(cls) -> str:
        """Generates self-contained Blender Python PBR node-graph synthesizer function."""
        presets_literal = repr(cls.PRESETS)
        return f'''
_ULTRON_PBR_PRESETS = {presets_literal}

def _ultron_ensure_mat_nodes(mat):
    if getattr(mat, "node_tree", None) is None:
        mat.use_nodes = True
    return mat.node_tree

def ultron_set_bsdf_input(bsdf, key, value):
    aliases = {{
        "Emission": ("Emission Color", "Emission"),
        "Emission Color": ("Emission Color", "Emission"),
        "Specular": ("Specular IOR Level", "Specular"),
        "Specular IOR Level": ("Specular IOR Level", "Specular"),
        "Transmission": ("Transmission Weight", "Transmission"),
        "Transmission Weight": ("Transmission Weight", "Transmission"),
        "Subsurface": ("Subsurface Weight", "Subsurface"),
        "Subsurface Weight": ("Subsurface Weight", "Subsurface"),
        "Clearcoat": ("Coat Weight", "Clearcoat"),
        "Coat Weight": ("Coat Weight", "Clearcoat"),
    }}
    for cand in aliases.get(key, (key,)):
        if cand in bsdf.inputs:
            bsdf.inputs[cand].default_value = value
            return True
    return False

def ultron_set_render_engine(preferred="BLENDER_EEVEE_NEXT"):
    try:
        scene = bpy.context.scene
        prop = scene.render.bl_rna.properties.get("engine")
        valid = [it.identifier for it in prop.enum_items] if prop else []
        for cand in (preferred, "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
            if not valid or cand in valid:
                scene.render.engine = cand
                return cand
    except Exception:
        pass
    return ""

def create_studio_pbr_material(name, preset="ANODIZED_TITANIUM_WEAR"):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = _ultron_ensure_mat_nodes(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    cfg = _ULTRON_PBR_PRESETS.get(preset, _ULTRON_PBR_PRESETS["ANODIZED_TITANIUM_WEAR"])
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if preset == "NEON_PLASMA_EMISSION":
        fres = nodes.new("ShaderNodeFresnel")
        fres.inputs["IOR"].default_value = float(cfg.get("fresnel_ior", 1.45))
        fres.location = (-360, 120)
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-120, 120)
        ramp.color_ramp.elements[0].color = cfg["core_color"]
        ramp.color_ramp.elements[1].color = cfg["base_color"]
        links.new(fres.outputs["Fac"], ramp.inputs["Fac"])
        bsdf.inputs["Base Color"].default_value = cfg["base_color"]
        bsdf.inputs["Roughness"].default_value = float(cfg.get("roughness", 0.12))
        if "Emission Color" in bsdf.inputs:
            links.new(ramp.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = float(cfg.get("emission_strength", 8.5))
        elif "Emission" in bsdf.inputs:
            links.new(ramp.outputs["Color"], bsdf.inputs["Emission"])
        return mat

    tc = nodes.new("ShaderNodeTexCoord")
    tc.location = (-680, 0)
    mp = nodes.new("ShaderNodeMapping")
    mp.location = (-480, 0)
    aniso = cfg.get("anisotropic_scale", (1.0, 1.0, 1.0))
    mp.inputs["Scale"].default_value = aniso
    links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-280, -40)
    noise.inputs["Scale"].default_value = float(cfg.get("noise_scale", 45.0))
    noise.inputs["Detail"].default_value = float(cfg.get("noise_detail", 8.0))
    links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (-60, 40)
    base_r = float(cfg.get("roughness", 0.25))
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (max(0.02, base_r - 0.10), max(0.02, base_r - 0.10), max(0.02, base_r - 0.10), 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (min(0.98, base_r + 0.18), min(0.98, base_r + 0.18), min(0.98, base_r + 0.18), 1.0)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])

    bump = nodes.new("ShaderNodeBump")
    bump.location = (-40, -180)
    bump.inputs["Strength"].default_value = float(cfg.get("bump_strength", 0.15))
    bump.inputs["Distance"].default_value = 0.02
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = float(cfg.get("metallic", 0.0))
    if "Transmission Weight" in bsdf.inputs and "transmission" in cfg:
        bsdf.inputs["Transmission Weight"].default_value = float(cfg["transmission"])
    elif "Transmission" in bsdf.inputs and "transmission" in cfg:
        bsdf.inputs["Transmission"].default_value = float(cfg["transmission"])
    if "ior" in cfg and "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(cfg["ior"])

    if cfg.get("use_pointiness_wear") and "edge_color" in cfg:
        geom = nodes.new("ShaderNodeNewGeometry")
        geom.location = (-480, 240)
        wear_ramp = nodes.new("ShaderNodeValToRGB")
        wear_ramp.location = (-260, 240)
        wear_ramp.color_ramp.elements[0].position = 0.48
        wear_ramp.color_ramp.elements[0].color = cfg["base_color"]
        wear_ramp.color_ramp.elements[1].position = 0.56
        wear_ramp.color_ramp.elements[1].color = cfg["edge_color"]
        links.new(geom.outputs["Pointiness"], wear_ramp.inputs["Fac"])
        links.new(wear_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = cfg["base_color"]
    return mat
'''


class ProceduralAssetArchitect:
    """Hierarchical scene-graph compiler and BMesh/Studio Rig script synthesizer."""

    @staticmethod
    def compute_bounding_sphere(
        aabbs: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    ) -> Tuple[Tuple[float, float, float], float]:
        """Computes combined world-space bounding sphere `(center_xyz, radius)` for any geometry list."""
        if not aabbs:
            return (0.0, 0.0, 0.5), 1.5
        mins = np.array([b[0] for b in aabbs], dtype=np.float64)
        maxs = np.array([b[1] for b in aabbs], dtype=np.float64)
        gmin = mins.min(axis=0)
        gmax = maxs.max(axis=0)
        center = 0.5 * (gmin + gmax)
        radius = max(0.35, float(0.5 * np.linalg.norm(gmax - gmin)))
        return (round(float(center[0]), 4), round(float(center[1]), 4), round(float(center[2]), 4)), round(radius, 4)

    @staticmethod
    def compute_studio_rig_transforms(
        center_xyz: Tuple[float, float, float],
        radius: float,
    ) -> Dict[str, Any]:
        """Computes proportional 3-point Area/Rim light placements and 35-deg isometric camera rig."""
        cx, cy, cz = center_xyz
        r = max(0.5, float(radius))
        dist = r * 3.1
        iso_az = math.radians(35.0)
        iso_el = math.radians(24.0)
        cam_loc = (
            round(cx + dist * math.cos(iso_el) * math.sin(iso_az), 3),
            round(cy - dist * math.cos(iso_el) * math.cos(iso_az), 3),
            round(cz + dist * math.sin(iso_el) + 0.15 * r, 3),
        )
        energy_scale = max(120.0, 95.0 * (r ** 2))
        return {
            "center": center_xyz,
            "radius": r,
            "camera": {
                "location": cam_loc,
                "focal_length": 50.0,
                "clip_start": 0.01,
                "clip_end": max(1000.0, round(r * 20.0, 2)),
            },
            "lights": {
                "key": {"type": "AREA", "location": (cx + r * 2.2, cy - r * 2.0, cz + r * 2.4), "kelvin": 5500, "color": (1.0, 0.94, 0.87), "energy": round(energy_scale * 1.4, 1), "size": round(r * 1.2, 2)},
                "fill": {"type": "AREA", "location": (cx - r * 2.4, cy - r * 1.4, cz + r * 1.1), "kelvin": 7000, "color": (0.76, 0.88, 1.0), "energy": round(energy_scale * 0.65, 1), "size": round(r * 1.8, 2)},
                "rim": {"type": "AREA", "location": (cx - r * 0.4, cy + r * 2.5, cz + r * 2.0), "kelvin": 6000, "color": (1.0, 0.82, 0.58), "energy": round(energy_scale * 1.1, 1), "size": round(r * 1.0, 2)},
            },
        }

    @staticmethod
    def get_bmesh_operator_library_code() -> str:
        """Returns deterministic BMesh, Curve, Array, Floorplan, Modifier Stack & Studio Rig bpy helpers."""
        return '''
def _ensure_collection_root(name="Root_Empty"):
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = 'PLAIN_AXES'
    bpy.context.scene.collection.objects.link(root)
    return root

def _link_obj(obj, parent=None):
    if obj.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj

def bmesh_chamfered_hull(name, size_xyz=(1.6, 1.2, 0.7), bevel_width=0.04, segments=2, location=(0, 0, 0), rotation_euler=(0, 0, 0), parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=float(bevel_width), segments=int(segments), affect='EDGES', clamp_overlap=True)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    _link_obj(obj, parent=parent)
    return obj

def bmesh_cylinder_part(name, radius=0.35, depth=0.4, vertices=24, bevel_width=0.01, location=(0, 0, 0), rotation_euler=(0, 0, 0), parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=int(vertices), radius1=float(radius), radius2=float(radius), depth=float(depth))
    if bevel_width > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=float(bevel_width), segments=2, affect='EDGES', clamp_overlap=True)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    _link_obj(obj, parent=parent)
    return obj

def bmesh_cone_part(name, radius1=0.4, radius2=0.06, depth=0.9, vertices=24, location=(0, 0, 0), rotation_euler=(0, 0, 0), parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=int(vertices), radius1=float(radius1), radius2=float(radius2), depth=float(depth))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    _link_obj(obj, parent=parent)
    return obj

def bmesh_organic_shell(name, size_xyz=(1.0, 1.4, 0.85), segments=20, ring_count=12, location=(0, 0, 0), rotation_euler=(0, 0, 0), parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=int(segments), v_segments=int(ring_count), radius=0.5)
    bmesh.ops.scale(bm, vec=(float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])), verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    _link_obj(obj, parent=parent)
    return obj

def bmesh_terrain_grid(name, size=10.0, cuts=24, amplitude=0.55, location=(0, 0, 0), parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=int(cuts), y_segments=int(cuts), size=float(size) * 0.5)
    for v in bm.verts:
        r_dist = math.hypot(v.co.x, v.co.y)
        ridge = math.sin(v.co.x * 0.85) * math.cos(v.co.y * 0.85) * float(amplitude)
        bowl = max(0.0, (r_dist - float(size) * 0.18)) * 0.14
        v.co.z = max(0.0, ridge + bowl + 0.15 * float(amplitude))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    _link_obj(obj, parent=parent)
    return obj

def bmesh_panel_inset_extrude(obj, thickness=0.04, depth=-0.025):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    top_faces = [f for f in bm.faces if f.normal.z > 0.6 or abs(f.normal.x) > 0.6]
    if top_faces:
        res = bmesh.ops.inset_region(bm, faces=top_faces, thickness=float(thickness), depth=float(depth), use_even_offset=True)
        _ = res
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    return obj

def procedural_cable_bundle(name, start_xyz, end_xyz, sag=0.18, count=3, radius=0.018, parent=None):
    created = []
    for i in range(max(1, int(count))):
        offset = (i - (count - 1) * 0.5) * radius * 2.6
        cd = bpy.data.curves.new(f"{name}_{i}_Curve", type='CURVE')
        cd.dimensions = '3D'
        cd.bevel_depth = float(radius)
        cd.bevel_resolution = 4
        sp = cd.splines.new('BEZIER')
        sp.bezier_points.add(2)
        p0 = (start_xyz[0] + offset, start_xyz[1], start_xyz[2])
        p2 = (end_xyz[0] + offset, end_xyz[1], end_xyz[2])
        pm = (0.5 * (p0[0] + p2[0]), 0.5 * (p0[1] + p2[1]), 0.5 * (p0[2] + p2[2]) - float(sag))
        for bp, co in zip(sp.bezier_points, (p0, pm, p2)):
            bp.co = co
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'
        c_obj = bpy.data.objects.new(f"{name}_{i}", cd)
        _link_obj(c_obj, parent=parent)
        created.append(c_obj)
    return created

def radial_array_assembly(name, proto_obj, count=8, axis='Z', parent=None):
    empty = bpy.data.objects.new(name + "_Pivot", None)
    _link_obj(empty, parent=parent)
    angle = (2.0 * math.pi) / max(2, int(count))
    if axis.upper() == 'X':
        empty.rotation_euler = (angle, 0.0, 0.0)
    elif axis.upper() == 'Y':
        empty.rotation_euler = (0.0, angle, 0.0)
    else:
        empty.rotation_euler = (0.0, 0.0, angle)
    arr = proto_obj.modifiers.new(name="Ultron_Array", type='ARRAY')
    arr.count = int(count)
    arr.use_relative_offset = False
    arr.use_object_offset = True
    arr.offset_object = empty
    return arr

def architectural_floorplan_extruder(name, width=7.5, depth=5.5, height=3.0, wall_thickness=0.22, stories=1, parent=None):
    obj = bmesh_chamfered_hull(name, size_xyz=(width, depth, height * stories), bevel_width=0.015, segments=1, location=(0.0, 0.0, 0.5 * height * stories), parent=parent)
    apply_studio_modifier_stack(obj, mirror_x=False, solidify_thickness=wall_thickness, bevel_width=0.012)
    return obj

def apply_studio_modifier_stack(obj, *, mirror_x=True, solidify_thickness=None, cutter_obj=None, bevel_width=0.015, subsurf_levels=0):
    if mirror_x:
        m = obj.modifiers.new(name="Ultron_Mirror", type='MIRROR')
        m.use_axis = (True, False, False)
        m.use_clip = True
        m.merge_threshold = 0.0001
    if solidify_thickness is not None and solidify_thickness > 0.0:
        s = obj.modifiers.new(name="Ultron_Solidify", type='SOLIDIFY')
        s.thickness = float(solidify_thickness)
        s.use_even_offset = True
    if cutter_obj is not None:
        cutter_obj.display_type = 'WIRE'
        cutter_obj.hide_render = True
        cutter_obj["_ultron_cutter"] = True
        b = obj.modifiers.new(name="Ultron_Boolean", type='BOOLEAN')
        b.operation = 'DIFFERENCE'
        b.solver = 'EXACT' if hasattr(b, 'solver') else 'FAST'
        b.object = cutter_obj
    bev = obj.modifiers.new(name="Ultron_Bevel", type='BEVEL')
    bev.width = float(bevel_width)
    bev.segments = 3
    bev.limit_method = 'ANGLE'
    bev.angle_limit = 0.523599
    if hasattr(bev, 'harden_normals'):
        bev.harden_normals = True
    if hasattr(bpy.types, 'WeightedNormalModifier') or True:
        try:
            wn = obj.modifiers.new(name="Ultron_WeightedNormal", type='WEIGHTED_NORMAL')
            wn.keep_sharp = True
        except Exception:
            pass
    if subsurf_levels > 0:
        sub = obj.modifiers.new(name="Ultron_Subsurf", type='SUBSURF')
        sub.levels = int(subsurf_levels)
        sub.render_levels = int(subsurf_levels) + 1
    bpy.context.view_layer.objects.active = obj
    try:
        bpy.ops.object.shade_smooth()
    except Exception:
        pass
    return obj

def setup_studio_cinematic_rig(target_objs=None):
    meshes = list(target_objs or [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render and not o.get('_ultron_cutter')])
    if not meshes:
        meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render]

    primary_mesh = None
    best_score = -1.0
    for o in meshes:
        nl = o.name.lower()
        name_bonus = 1000.0 if any(k in nl for k in ("hull", "primary", "body", "chassis", "blade", "dome", "shell", "fuselage", "terrain")) else 0.0
        diag = (o.dimensions.x ** 2 + o.dimensions.y ** 2 + o.dimensions.z ** 2) ** 0.5
        sc = name_bonus + float(diag)
        if sc > best_score:
            best_score = sc
            primary_mesh = o

    # Ground-plane contact enforcement: snap assembled asset so min_z == 0.0
    if meshes:
        bpy.context.view_layer.update()
        zs_pre = []
        for o in meshes:
            for c in o.bound_box:
                zs_pre.append((o.matrix_world @ mathutils.Vector(c)).z)
        if zs_pre:
            min_z_world = min(zs_pre)
            if abs(min_z_world) > 1e-4:
                roots = [o for o in bpy.context.scene.objects if o.parent is None and o.type not in ('CAMERA', 'LIGHT')]
                for rt in roots:
                    rt.location.z -= min_z_world
                bpy.context.view_layer.update()

    if not meshes:
        center = (0.0, 0.0, 0.5)
        r = 1.5
    else:
        xs, ys, zs = [], [], []
        for o in meshes:
            for c in o.bound_box:
                wc = o.matrix_world @ mathutils.Vector(c)
                xs.append(wc.x); ys.append(wc.y); zs.append(wc.z)
        gmin = mathutils.Vector((min(xs), min(ys), min(zs)))
        gmax = mathutils.Vector((max(xs), max(ys), max(zs)))
        cvec = 0.5 * (gmin + gmax)
        center = (cvec.x, cvec.y, cvec.z)
        r = max(0.5, 0.5 * (gmax - gmin).length)

    target_empty = bpy.data.objects.new("Ultron_Camera_Target", None)
    target_empty.location = center
    bpy.context.scene.collection.objects.link(target_empty)

    dist = r * 3.1
    az = math.radians(35.0)
    el = math.radians(24.0)
    cam_loc = (
        center[0] + dist * math.cos(el) * math.sin(az),
        center[1] - dist * math.cos(el) * math.cos(az),
        center[2] + dist * math.sin(el) + 0.15 * r,
    )
    bpy.ops.object.camera_add(location=cam_loc)
    cam = bpy.context.active_object
    cam.data.lens = 50.0
    cam.data.clip_start = 0.01
    cam.data.clip_end = max(1000.0, r * 20.0)
    tr = cam.constraints.new(type='TRACK_TO')
    tr.target = target_empty
    tr.track_axis = 'TRACK_NEGATIVE_Z'
    tr.up_axis = 'UP_Y'
    bpy.context.scene.camera = cam

    esc = max(120.0, 95.0 * (r ** 2))
    light_specs = [
        ("Studio_Key_Light", (center[0] + r * 2.2, center[1] - r * 2.0, center[2] + r * 2.4), esc * 1.4, (1.0, 0.94, 0.87), r * 1.2),
        ("Studio_Fill_Light", (center[0] - r * 2.4, center[1] - r * 1.4, center[2] + r * 1.1), esc * 0.65, (0.76, 0.88, 1.0), r * 1.8),
        ("Studio_Rim_Light", (center[0] - r * 0.4, center[1] + r * 2.5, center[2] + r * 2.0), esc * 1.1, (1.0, 0.82, 0.58), r * 1.0),
    ]
    for lname, lloc, lener, lcol, lsize in light_specs:
        bpy.ops.object.light_add(type='AREA', location=lloc)
        lt = bpy.context.active_object
        lt.name = lname
        lt.data.energy = lener
        lt.data.color = lcol
        lt.data.size = lsize
        ltr = lt.constraints.new(type='TRACK_TO')
        ltr.target = target_empty
        ltr.track_axis = 'TRACK_NEGATIVE_Z'
        ltr.up_axis = 'UP_Y'

    ultron_set_render_engine()

    # Ensure primary hull MESH (never Studio_Rim_Light) is selected & active for downstream hotkeys
    for _obj in bpy.context.scene.objects:
        try:
            _obj.select_set(False)
        except Exception:
            pass
    if primary_mesh is not None:
        try:
            primary_mesh.select_set(True)
        except Exception:
            pass
        bpy.context.view_layer.objects.active = primary_mesh
'''

    def compile_prompt_blueprint(self, prompt: str) -> SceneGraphBlueprint:
        """Decomposes a prompt into one of 8 studio hierarchical SceneGraphBlueprints."""
        low = (prompt or "").lower()
        clean_root = re.sub(r"[^A-Za-z0-9_]+", "_", (prompt or "Ultron_Asset").strip())[:24].strip("_") or "Ultron_Asset"
        root_name = f"Root_{clean_root}"

        if any(k in low for k in ("villa", "house", "building", "architect", "tower", "pavilion", "mansion", "castle")):
            cat = "architecture"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (8.0, 6.0, 5.5), "ARCHITECTURAL_CONCRETE_PBR"),
                ComponentNode("Villa_Core_Shell", "hull", "floorplan", root_name, (0.0, 0.0, 1.5), (7.6, 5.6, 3.0), "ARCHITECTURAL_CONCRETE_PBR", default_hard_surface_stack(mirror_x=False, solidify_thickness=0.22, cutter_name="Window_Cutters", bevel_width=0.012)),
                ComponentNode("Window_Cutters", "cutter", "chamfered_hull", root_name, (0.0, -2.5, 1.5), (5.2, 1.2, 1.8), "FROSTED_ARCH_GLASS"),
                ComponentNode("Glazed_Facade_Pane", "subassembly", "chamfered_hull", root_name, (0.0, -2.55, 1.5), (5.1, 0.08, 1.75), "FROSTED_ARCH_GLASS", default_hard_surface_stack(mirror_x=False, bevel_width=0.008)),
                ComponentNode("Upper_Deck_Cantilever", "detail", "chamfered_hull", root_name, (0.6, 0.2, 3.3), (6.4, 4.8, 0.28), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=False, bevel_width=0.015)),
                ComponentNode("Portico_Column_Left", "detail", "cylinder", root_name, (-2.6, -2.95, 1.5), (0.28, 0.28, 3.0), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, bevel_width=0.008)),
            ]
        elif any(k in low for k in ("katana", "sword", "blade", "rifle", "weapon", "sabre", "gun", "axe", "hammer")):
            cat = "weapon"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (2.2, 0.3, 0.4), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Katana_Monosteel_Blade", "hull", "chamfered_hull", root_name, (0.0, 0.0, 0.8), (0.04, 1.65, 0.09), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, bevel_width=0.006)),
                ComponentNode("Tsuba_Guard_Ring", "subassembly", "radial_array", root_name, (0.0, -0.78, 0.8), (0.22, 0.04, 0.22), "GOLD_CIRCUIT_TRACE", default_hard_surface_stack(mirror_x=True, bevel_width=0.008)),
                ComponentNode("Tsuka_Carbon_Grip", "subassembly", "chamfered_hull", root_name, (0.0, -1.02, 0.8), (0.055, 0.42, 0.075), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.01)),
                ComponentNode("Pommel_Core_Cap", "detail", "cylinder", root_name, (0.0, -1.26, 0.8), (0.09, 0.09, 0.09), "GOLD_CIRCUIT_TRACE", default_hard_surface_stack(mirror_x=False, bevel_width=0.004), extra={"rot": (1.5708, 0.0, 0.0)}),
                ComponentNode("Energy_Conduit_Cables", "detail", "cable_bundle", root_name, (0.0, -0.78, 0.8), (0.03, 0.65, 0.03), "NEON_PLASMA_EMISSION"),
            ]
        elif any(k in low for k in ("helmet", "mask", "visor", "iron man", "cowl", "headgear")):
            cat = "prop_helmet"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (1.1, 1.2, 1.2), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Helmet_Cranium_Dome", "hull", "organic_shell", root_name, (0.0, 0.0, 0.72), (0.86, 0.96, 0.88), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, solidify_thickness=0.03, cutter_name="Helmet_Visor_Cutter", bevel_width=0.01)),
                ComponentNode("Helmet_Visor_Cutter", "cutter", "chamfered_hull", root_name, (0.0, -0.44, 0.72), (0.64, 0.36, 0.28), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Helmet_Emissive_Visor", "subassembly", "chamfered_hull", root_name, (0.0, -0.40, 0.72), (0.58, 0.14, 0.20), "NEON_PLASMA_EMISSION", default_hard_surface_stack(mirror_x=True, bevel_width=0.008)),
                ComponentNode("Helmet_Jaw_Guard", "subassembly", "chamfered_hull", root_name, (0.0, -0.28, 0.36), (0.68, 0.62, 0.32), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.012)),
                ComponentNode("Ear_Comms_Pod", "detail", "cylinder", root_name, (0.46, 0.0, 0.66), (0.24, 0.24, 0.14), "GOLD_CIRCUIT_TRACE", default_hard_surface_stack(mirror_x=True, bevel_width=0.006), extra={"rot": (0.0, 1.5708, 0.0)}),
            ]
        elif any(k in low for k in ("car", "supercar", "sports car", "vehicle", "truck", "coupe", "rover", "motorcycle", "tank")):
            cat = "vehicle"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (2.2, 4.4, 1.3), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Vehicle_Aero_Chassis", "hull", "panel_inset", root_name, (0.0, 0.0, 0.56), (1.84, 4.15, 0.58), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, cutter_name="Wheel_Arch_Cutter", bevel_width=0.025)),
                ComponentNode("Wheel_Arch_Cutter", "cutter", "cylinder", root_name, (0.86, 1.32, 0.38), (0.88, 0.88, 0.45), "BRUSHED_CARBON_FIBER", extra={"rot": (0.0, 1.5708, 0.0)}),
                ComponentNode("Cockpit_Glass_Canopy", "subassembly", "chamfered_hull", root_name, (0.0, -0.15, 0.96), (1.36, 1.85, 0.42), "FROSTED_ARCH_GLASS", default_hard_surface_stack(mirror_x=True, bevel_width=0.04, subsurf_levels=1)),
                ComponentNode("Front_Wheel_Tire", "subassembly", "cylinder", root_name, (0.88, 1.32, 0.36), (0.72, 0.72, 0.28), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.015), extra={"rot": (0.0, 1.5708, 0.0)}),
                ComponentNode("Rear_Wheel_Tire", "subassembly", "cylinder", root_name, (0.88, -1.32, 0.36), (0.76, 0.76, 0.32), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.015), extra={"rot": (0.0, 1.5708, 0.0)}),
                ComponentNode("Rear_Wing_Spoiler", "detail", "chamfered_hull", root_name, (0.0, -1.96, 1.02), (1.76, 0.36, 0.07), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=False, bevel_width=0.008)),
                ComponentNode("Headlight_Plasma_Bar", "detail", "chamfered_hull", root_name, (0.62, 2.05, 0.56), (0.36, 0.08, 0.09), "NEON_PLASMA_EMISSION", default_hard_surface_stack(mirror_x=True, bevel_width=0.005)),
            ]
        elif any(k in low for k in ("rocket", "spaceship", "spacecraft", "jet", "airplane", "fighter", "shuttle", "missile")) or ("drone" in low and "mech" not in low):
            cat = "aerospace"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (2.4, 2.4, 4.4), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Aerospace_Primary_Fuselage", "hull", "cylinder", root_name, (0.0, 0.0, 1.65), (0.96, 0.96, 2.4), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=False, bevel_width=0.015)),
                ComponentNode("Nosecone_Fairing", "subassembly", "cone", root_name, (0.0, 0.0, 3.35), (0.96, 0.04, 1.05), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=False, bevel_width=0.008)),
                ComponentNode("Delta_Stabilizer_Fin", "subassembly", "chamfered_hull", root_name, (0.72, 0.0, 0.72), (0.68, 0.08, 0.85), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.01)),
                ComponentNode("Thruster_Bell_Nozzle", "detail", "cone", root_name, (0.0, 0.0, 0.25), (0.28, 0.46, 0.45), "GOLD_CIRCUIT_TRACE", default_hard_surface_stack(mirror_x=False, bevel_width=0.006)),
                ComponentNode("Plasma_Afterburner_Core", "detail", "cylinder", root_name, (0.0, 0.0, 0.14), (0.32, 0.32, 0.18), "NEON_PLASMA_EMISSION"),
            ]
        elif any(k in low for k in ("dragon", "creature", "monster", "dinosaur", "wolf", "beast", "character", "humanoid")):
            cat = "organic_creature"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (2.8, 3.6, 2.0), "BRUSHED_CARBON_FIBER"),
                ComponentNode("Creature_Torso_Body", "hull", "organic_shell", root_name, (0.0, 0.0, 1.05), (1.05, 1.85, 0.92), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.01, subsurf_levels=1)),
                ComponentNode("Creature_Cranium_Head", "subassembly", "organic_shell", root_name, (0.0, 1.25, 1.48), (0.58, 0.82, 0.54), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, bevel_width=0.01, subsurf_levels=1)),
                ComponentNode("Creature_Wing_Span", "subassembly", "chamfered_hull", root_name, (1.15, 0.15, 1.45), (1.55, 0.78, 0.08), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, bevel_width=0.015, subsurf_levels=1)),
                ComponentNode("Creature_Tail_Spine", "detail", "cone", root_name, (0.0, -1.55, 0.92), (0.36, 0.05, 1.45), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=False, bevel_width=0.01, subsurf_levels=1), extra={"rot": (1.42, 0.0, 0.0)}),
                ComponentNode("Creature_Optic_Eyes", "detail", "organic_shell", root_name, (0.19, 1.42, 1.56), (0.12, 0.14, 0.10), "NEON_PLASMA_EMISSION", default_hard_surface_stack(mirror_x=True, bevel_width=0.004)),
            ]
        elif any(k in low for k in ("terrain", "landscape", "mountain", "island", "canyon", "monolith", "planet", "environment", "world", "forest")):
            cat = "environment"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (10.0, 10.0, 4.0), "ARCHITECTURAL_CONCRETE_PBR"),
                ComponentNode("Terrain_Primary_Ground", "hull", "terrain_grid", root_name, (0.0, 0.0, 0.0), (10.0, 10.0, 1.2), "ARCHITECTURAL_CONCRETE_PBR", default_hard_surface_stack(mirror_x=False, bevel_width=0.005)),
                ComponentNode("Focal_Obsidian_Monolith", "subassembly", "chamfered_hull", root_name, (0.0, 0.4, 1.85), (0.95, 0.42, 3.2), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=False, bevel_width=0.02)),
                ComponentNode("Crystal_Outcrop_Cluster", "detail", "cone", root_name, (2.1, -1.3, 0.95), (0.45, 0.08, 1.65), "NEON_PLASMA_EMISSION", default_hard_surface_stack(mirror_x=True, bevel_width=0.008)),
                ComponentNode("Basin_Water_Plane", "detail", "chamfered_hull", root_name, (-1.8, -1.6, 0.18), (3.4, 2.8, 0.06), "FROSTED_ARCH_GLASS", default_hard_surface_stack(mirror_x=False, bevel_width=0.005)),
            ]
        else:
            cat = "hard_surface_mech"
            comps = [
                ComponentNode(root_name, "root", "empty", None, (0.0, 0.0, 0.0), (2.6, 2.2, 1.8), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Primary_Chassis_Hull", "hull", "panel_inset", root_name, (0.0, 0.0, 0.9), (1.7, 1.35, 0.72), "ANODIZED_TITANIUM_WEAR", default_hard_surface_stack(mirror_x=True, cutter_name="Chassis_Vent_Cutter", bevel_width=0.018)),
                ComponentNode("Chassis_Vent_Cutter", "cutter", "chamfered_hull", root_name, (0.45, -0.58, 0.96), (0.42, 0.35, 0.24), "ANODIZED_TITANIUM_WEAR"),
                ComponentNode("Carbon_Armature_Pod", "subassembly", "chamfered_hull", root_name, (0.98, 0.05, 0.86), (0.48, 0.76, 0.46), "BRUSHED_CARBON_FIBER", default_hard_surface_stack(mirror_x=True, bevel_width=0.015)),
                ComponentNode("Core_Turbine_Array", "subassembly", "radial_array", root_name, (0.0, -0.68, 0.9), (0.38, 0.14, 0.38), "GOLD_CIRCUIT_TRACE", default_hard_surface_stack(mirror_x=False, bevel_width=0.008)),
                ComponentNode("Plasma_Optic_Core", "detail", "chamfered_hull", root_name, (0.0, -0.70, 0.9), (0.24, 0.12, 0.24), "NEON_PLASMA_EMISSION"),
                ComponentNode("Harness_Conduit_Cables", "detail", "cable_bundle", root_name, (0.0, 0.0, 0.68), (0.95, 0.4, 0.25), "BRUSHED_CARBON_FIBER"),
            ]

        aabbs: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
        for c in comps:
            if c.tier in ("root", "cutter"):
                continue
            cx, cy, cz = c.location
            hx, hy, hz = c.size[0] * 0.5, c.size[1] * 0.5, c.size[2] * 0.5
            aabbs.append(((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz)))
        return SceneGraphBlueprint(prompt=prompt or clean_root, root_name=root_name, category=cat, components=comps, aabbs=aabbs)

    def compile_bpy_script(self, prompt: str) -> str:
        """Synthesizes a complete AST-valid, studio-grade procedural Blender Python script."""
        bp = self.compile_prompt_blueprint(prompt)
        center, radius = self.compute_bounding_sphere(bp.aabbs)
        rig_info = self.compute_studio_rig_transforms(center, radius)

        lines: List[str] = [
            "import bpy",
            "import math",
            "import bmesh",
            "import mathutils",
            "",
            "# Reset default scene cleanly",
            "bpy.ops.object.select_all(action='SELECT')",
            "bpy.ops.object.delete()",
            PBRShaderForge.generate_bpy_library_code().strip(),
            "",
            self.get_bmesh_operator_library_code().strip(),
            "",
            f"root = _ensure_collection_root({bp.root_name!r})",
            "mats = {}",
            "for _preset in ('ANODIZED_TITANIUM_WEAR', 'BRUSHED_CARBON_FIBER', 'ARCHITECTURAL_CONCRETE_PBR', 'FROSTED_ARCH_GLASS', 'NEON_PLASMA_EMISSION', 'GOLD_CIRCUIT_TRACE'):",
            "    mats[_preset] = create_studio_pbr_material('Mat_' + _preset, preset=_preset)",
        ]

        cutter_objs = {c.name for c in bp.components if c.tier == "cutter"}
        # Build cutters first so boolean modifiers can bind cleanly
        ordered_comps = [c for c in bp.components if c.tier == "cutter"] + [
            c for c in bp.components if c.tier not in ("root", "cutter")
        ]

        for c in ordered_comps:
            var = re.sub(r"[^a-zA-Z0-9_]", "_", c.name).lower()
            rot = tuple(c.extra.get("rot", (0.0, 0.0, 0.0)))
            if c.primitive == "floorplan":
                lines.append(
                    f"{var} = architectural_floorplan_extruder({c.name!r}, width={c.size[0]}, depth={c.size[1]}, height={c.size[2]}, wall_thickness=0.22, parent=root)"
                )
            elif c.primitive == "cable_bundle":
                sx, sy, sz = c.location
                lines.append(
                    f"procedural_cable_bundle({c.name!r}, ({sx - 0.55:.3f}, {sy - 0.15:.3f}, {sz:.3f}), ({sx + 0.55:.3f}, {sy + 0.20:.3f}, {sz + 0.14:.3f}), sag=0.16, count=3, radius=0.016, parent=root)"
                )
                continue
            elif c.primitive == "cylinder":
                rad = max(0.02, 0.5 * max(float(c.size[0]), float(c.size[1])))
                lines.append(
                    f"{var} = bmesh_cylinder_part({c.name!r}, radius={rad:.4f}, depth={float(c.size[2]):.4f}, vertices=28, bevel_width=0.01, location={c.location!r}, rotation_euler={rot!r}, parent=root)"
                )
            elif c.primitive == "cone":
                lines.append(
                    f"{var} = bmesh_cone_part({c.name!r}, radius1={max(0.02, 0.5 * float(c.size[0])):.4f}, radius2={max(0.015, 0.5 * float(c.size[1])):.4f}, depth={float(c.size[2]):.4f}, vertices=28, location={c.location!r}, rotation_euler={rot!r}, parent=root)"
                )
            elif c.primitive == "organic_shell":
                lines.append(
                    f"{var} = bmesh_organic_shell({c.name!r}, size_xyz={c.size!r}, segments=24, ring_count=14, location={c.location!r}, rotation_euler={rot!r}, parent=root)"
                )
            elif c.primitive == "terrain_grid":
                lines.append(
                    f"{var} = bmesh_terrain_grid({c.name!r}, size={max(float(c.size[0]), float(c.size[1])):.3f}, cuts=24, amplitude={0.45 * float(c.size[2]):.3f}, location={c.location!r}, parent=root)"
                )
            else:
                lines.append(
                    f"{var} = bmesh_chamfered_hull({c.name!r}, size_xyz={c.size!r}, bevel_width={0.018 if c.tier=='hull' else 0.012}, segments=2, location={c.location!r}, rotation_euler={rot!r}, parent=root)"
                )
                if c.primitive == "panel_inset":
                    lines.append(f"bmesh_panel_inset_extrude({var}, thickness=0.04, depth=-0.02)")
                elif c.primitive == "radial_array":
                    lines.append(f"radial_array_assembly({c.name!r}, {var}, count=8, axis='Y', parent=root)")

            if c.tier == "cutter":
                lines.append(f"{var}.display_type = 'WIRE'")
                lines.append(f"{var}.hide_render = True")
                lines.append(f"{var}['_ultron_cutter'] = True")
            else:
                lines.append(f"{var}.data.materials.append(mats.get({c.material_preset!r}))")
                bool_cutter = None
                for ms in c.modifiers:
                    if ms.mod_type == "BOOLEAN" and ms.params.get("cutter") in cutter_objs:
                        bool_cutter = re.sub(r"[^a-zA-Z0-9_]", "_", str(ms.params["cutter"])).lower()
                mirror_x = any(ms.mod_type == "MIRROR" for ms in c.modifiers)
                solid_t = next((ms.params.get("thickness") for ms in c.modifiers if ms.mod_type == "SOLIDIFY"), None)
                sub_lvls = next((int(ms.params.get("levels", 0)) for ms in c.modifiers if ms.mod_type == "SUBSURF"), 0)
                if c.primitive != "floorplan":
                    lines.append(
                        f"apply_studio_modifier_stack({var}, mirror_x={mirror_x}, solidify_thickness={solid_t!r}, cutter_obj={bool_cutter or 'None'}, bevel_width=0.015, subsurf_levels={sub_lvls})"
                    )

        lines.extend([
            "setup_studio_cinematic_rig()",
            "for area in getattr(bpy.context.screen, 'areas', []):",
            "    if area.type == 'VIEW_3D':",
            "        for space in area.spaces:",
            "            if space.type == 'VIEW_3D':",
            "                space.shading.type = 'MATERIAL'",
            f"print('CHRONOS-OMEGA Studio Asset Built: category={bp.category}, radius={rig_info['radius']}')",
        ])
        script = "\n".join(lines) + "\n"
        # Guarantee generated code parses cleanly via AST
        ast.parse(script)
        return script

    def normalize_blender5_compat(self, script_code: str) -> str:
        """Upgrades LLM-generated bpy scripts for Blender 5.3 EEVEE Next & Principled BSDF v2 safety."""
        code = script_code or ""
        # Replace bare `var.use_nodes = True` with safe node_tree guard (avoids Blender 5.3/6.0 deprecation warning)
        code = re.sub(
            r"^([ \t]*)([A-Za-z_][A-Za-z0-9_\.]*)\.use_nodes\s*=\s*True\b",
            r"\1if getattr(\2, 'node_tree', None) is None: \2.use_nodes = True",
            code,
            flags=re.MULTILINE,
        )
        # Map legacy Principled BSDF input keys onto Blender 4.x/5.x equivalents via helper
        code = re.sub(
            r"(\b[A-Za-z_][A-Za-z0-9_]*)\.inputs\[(['\"])(Emission|Specular|Transmission|Subsurface|Clearcoat)\2\]\.default_value\s*=\s*([^\n]+)",
            r"ultron_set_bsdf_input(\1, '\3', \4)",
            code,
        )
        # Guard legacy render.engine assignments
        code = re.sub(
            r"^([ \t]*)(?:bpy\.context\.scene|scene)\.render\.engine\s*=\s*(['\"])BLENDER_EEVEE(?:_NEXT)?\2",
            r"\1ultron_set_render_engine('BLENDER_EEVEE_NEXT')",
            code,
            flags=re.MULTILINE,
        )
        return code

    def inject_studio_preamble_if_needed(self, script_code: str, prompt_goal: str = "") -> str:
        """Upgrades LLM-generated bpy scripts with PBRShaderForge, BMesh studio helpers, and Blender 5.3 compat."""
        code = (script_code or "").strip()
        if not code:
            return self.compile_bpy_script(prompt_goal)
        code = self.normalize_blender5_compat(code)
        if "setup_studio_cinematic_rig" in code and "create_studio_pbr_material" in code:
            return code
        preamble = "\n".join([
            "import bpy, math, bmesh, mathutils",
            PBRShaderForge.generate_bpy_library_code().strip(),
            self.get_bmesh_operator_library_code().strip(),
        ])
        if "import bpy" in code:
            return code.replace("import bpy", preamble, 1)
        return preamble + "\n" + code


blender_architect = ProceduralAssetArchitect()
