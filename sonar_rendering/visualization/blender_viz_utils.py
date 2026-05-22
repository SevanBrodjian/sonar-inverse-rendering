from __future__ import annotations

# Shared Blender visualization helpers used by render scripts
import math
from typing import Iterable, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Vector

# -------------------- Materials --------------------
_MAT_CACHE = {}


def get_mat(rgb: Sequence[float]) -> bpy.types.Material:
    """
    Get or create a cached Material for an RGB color.
    Uses Principled BSDF with Base Color set and a dithered surface method
    for better viewport display consistency.
    """
    r, g, b = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    key = (round(r, 6), round(g, 6), round(b, 6))
    if key in _MAT_CACHE:
        return _MAT_CACHE[key]

    m = bpy.data.materials.new(name=f"Mat_{key}")
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        # Keep fully opaque by default
        bsdf.inputs.get("Alpha", None)
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = 1.0
    # Viewport color
    m.diffuse_color = (r, g, b, 1.0)
    # Better alpha handling in viewport without forcing blended transparency
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    m.use_backface_culling = False

    _MAT_CACHE[key] = m
    return m


def assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    slots = obj.data.materials
    if slots:
        slots[0] = mat
    else:
        slots.append(mat)
    obj.active_material_index = 0
    obj.active_material = mat


# -------------------- Scene setup --------------------
def reset_to_factory_settings() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_viewport_shading(
    shading_type: str = "RENDERED",
    use_scene_lights: bool = True,
    use_scene_world: bool = True,
) -> None:
    bpy.context.preferences.inputs.view_rotate_method = "TRACKBALL"
    wm = bpy.context.window_manager
    for window in wm.windows:
        screen = window.screen
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "WINDOW":
                        with bpy.context.temp_override(
                            window=window, area=area, region=region
                        ):
                            space = area.spaces.active
                            space.shading.type = shading_type
                            space.shading.use_scene_lights = use_scene_lights
                            space.shading.use_scene_world = use_scene_world


def create_camera(
    location: Tuple[float, float, float] = (0.0, 23.0, -7.0),
    rotation_euler_deg: Tuple[float, float, float] = (-90.0, 90.0, 0.0),
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = location
    cam.rotation_euler = tuple(math.radians(a) for a in rotation_euler_deg)
    bpy.context.scene.camera = cam
    return cam


def create_sun_light(
    name: str = "Sun", location: Tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name, type="SUN")
    light = bpy.data.objects.new(name, light_data)
    bpy.context.collection.objects.link(light)
    light.location = location
    return light


# -------------------- Orientation helpers --------------------
def compute_rotation_from_normal(normal: Iterable[float]) -> bpy.types.Euler:
    up = Vector((0.0, 0.0, 1.0))
    n = Vector(normal).normalized()
    return up.rotation_difference(n).to_euler()


def look_at(obj: bpy.types.Object, target: Iterable[float]) -> None:
    direction = Vector(target) - obj.location
    quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = quat.to_euler()


# -------------------- Primitive meshes --------------------
def create_uv_sphere_mesh(radius: float = 1.0) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new("Sphere")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def create_plane_mesh(size: float = 1.0) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new("Plane")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=size)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def create_sphere_object(
    center: Sequence[float],
    radius: float,
    color: Sequence[float],
    parent_collection: Optional[bpy.types.Collection] = None,
    base_sphere_mesh: Optional[bpy.types.Mesh] = None,
) -> bpy.types.Object:
    mesh = (
        base_sphere_mesh.copy() if base_sphere_mesh else create_uv_sphere_mesh(radius)
    )
    ob = bpy.data.objects.new("Sphere", mesh)
    (parent_collection or bpy.context.scene.collection).objects.link(ob)
    ob.location = Vector(center)
    assign_mat(ob, get_mat(color))
    return ob


def create_plane_object(
    point: Sequence[float],
    normal: Sequence[float],
    size: float,
    color: Sequence[float],
    parent_collection: Optional[bpy.types.Collection] = None,
    base_plane_mesh: Optional[bpy.types.Mesh] = None,
) -> bpy.types.Object:
    mesh = base_plane_mesh.copy() if base_plane_mesh else create_plane_mesh(size)
    ob = bpy.data.objects.new("Plane", mesh)
    (parent_collection or bpy.context.scene.collection).objects.link(ob)
    ob.rotation_euler = compute_rotation_from_normal(normal)
    ob.location = Vector(point)
    assign_mat(ob, get_mat(color))
    return ob


# -------------------- Seafloor meshes --------------------
def build_polar_seafloor_mesh(
    heights: Sequence[Sequence[float]],
    r_min: float,
    dr: float,
    beam_centers: Sequence[float],
) -> bpy.types.Mesh:
    nr = len(heights)
    naz = len(heights[0]) if nr > 0 else 0
    mesh = bpy.data.meshes.new("PolarSeafloor")
    bm = bmesh.new()

    if not beam_centers or len(beam_centers) != naz:
        beam_centers = [0.0 + i * (2 * math.pi / max(1, naz)) for i in range(naz)]

    for iaz in range(naz):
        az = float(beam_centers[iaz])
        for ir in range(nr):
            r = r_min + ir * dr
            theta = float(heights[ir][iaz])
            rho = r * math.cos(theta)  # horizontal component
            x = rho * math.sin(az)
            z = -rho * math.cos(az)
            y = r * math.sin(theta)
            bm.verts.new((x, y, z))
    bm.verts.ensure_lookup_table()

    for iaz in range(naz - 1):
        for ir in range(nr - 1):
            v0 = bm.verts[iaz * nr + ir]
            v1 = bm.verts[iaz * nr + ir + 1]
            v2 = bm.verts[(iaz + 1) * nr + ir + 1]
            v3 = bm.verts[(iaz + 1) * nr + ir]
            bm.faces.new((v0, v1, v2, v3))

    bm.to_mesh(mesh)
    bm.free()
    return mesh


def create_polar_seafloor_object(
    heights: Sequence[Sequence[float]],
    r_min: float,
    dr: float,
    beam_centers: Sequence[float],
    color: Sequence[float],
    parent_collection: Optional[bpy.types.Collection] = None,
) -> bpy.types.Object:
    mesh = build_polar_seafloor_mesh(heights, r_min, dr, beam_centers)
    obj = bpy.data.objects.new("PolarSeafloor", mesh)
    (parent_collection or bpy.context.scene.collection).objects.link(obj)
    assign_mat(obj, get_mat(color))
    return obj
