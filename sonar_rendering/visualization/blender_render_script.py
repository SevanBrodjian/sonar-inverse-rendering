# blender_render_script.py

import json
import sys

from sonar_rendering.visualization.blender_viz_utils import (
    create_camera,
    create_plane_object,
    create_polar_seafloor_object,
    create_sphere_object,
    create_sun_light,
    get_mat,
    reset_to_factory_settings,
    setup_viewport_shading,
)

# --- parse scene JSON path from argv ---
if "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1 :]
else:
    args = []
scene_path = args[0] if args else "scene.json"

# No script-local helpers; using blender_viz_utils


# --------- fresh start & load ----------
reset_to_factory_settings()

with open(scene_path, "r") as f:
    data = json.load(f)

# --- instantiate objects ---
for item in data.get("objects", []):
    typ = item.get("type")
    color = item.get("color", [0.8, 0.8, 0.8])
    mat = get_mat(color)

    if typ == "sphere":
        create_sphere_object(
            center=item.get("center", [0, 0, 0]),
            radius=float(item.get("radius", 1.0)),
            color=color,
        )
    elif typ == "plane":
        create_plane_object(
            point=item.get("point", [0, 0, 0]),
            normal=item.get("normal", [0, 0, 1]),
            size=10.0,
            color=color,
        )
    elif typ == "polar_seafloor":
        create_polar_seafloor_object(
            heights=item.get("heights", []),
            r_min=float(item.get("r_min", 0.0)),
            dr=float(item.get("dr", 1.0)),
            beam_centers=item.get("beam_centers", []),
            color=color,
        )
    else:
        print(f"Unsupported object type: {typ}")

# --------- camera ----------
create_camera(location=(0, 23, -7), rotation_euler_deg=(-90, 90, 0))

# --------- light ----------
create_sun_light(location=(0, 0, 0))

# --- viewport shading (UI only) ---
setup_viewport_shading(
    shading_type="RENDERED", use_scene_lights=True, use_scene_world=True
)
