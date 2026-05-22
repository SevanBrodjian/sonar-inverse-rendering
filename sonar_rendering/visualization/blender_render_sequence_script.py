# blender_render_sequence_script.py
import json
import sys

import bpy

from sonar_rendering.visualization.blender_viz_utils import (
    create_camera,
    create_plane_object,
    create_polar_seafloor_object,
    create_sphere_object,
    create_sun_light,
    reset_to_factory_settings,
    setup_viewport_shading,
)

# --------- args ----------
if "--" in sys.argv:
    args = sys.argv[sys.argv.index("--") + 1 :]
else:
    args = []
scene_path = args[0] if args else "scene_sequence.json"


# --------- visibility keyframing ----------
def animate_visibility(obj, frame_on_start, frame_on_end, default_start=1):
    scn = bpy.context.scene
    scn.frame_set(default_start)
    obj.hide_viewport = True
    obj.keyframe_insert(data_path="hide_viewport", frame=default_start)

    scn.frame_set(frame_on_start)
    obj.hide_viewport = False
    obj.keyframe_insert(data_path="hide_viewport", frame=frame_on_start)

    scn.frame_set(frame_on_end + 1)
    obj.hide_viewport = True
    obj.keyframe_insert(data_path="hide_viewport", frame=frame_on_end + 1)


# --------- fresh start & load ----------
reset_to_factory_settings()

with open(scene_path, "r") as f:
    data = json.load(f)

frames = data["frames"]  # list of {"objects":[...]}
fps = int(data.get("fps", 24))
seconds_per_scene = float(data.get("seconds_per_scene", 1.0))
frames_per_scene = max(1, int(round(fps * seconds_per_scene)))

# --------- scene/time ----------
scene = bpy.context.scene
scene.render.fps = fps
scene.frame_start = 1
scene.frame_end = len(frames) * frames_per_scene

# --------- per-frame collections + objects ----------
root_seq = bpy.data.collections.new("Sequence")
scene.collection.children.link(root_seq)

for i, frame_data in enumerate(frames):
    coll = bpy.data.collections.new(f"Frame_{i:03d}")
    root_seq.children.link(coll)

    for obj in frame_data.get("objects", []):
        t = obj.get("type")
        color = obj.get("color", [0.8, 0.8, 0.8])

        if t == "sphere":
            inst = create_sphere_object(
                center=obj["center"],
                radius=float(obj["radius"]),
                color=color,
                parent_collection=coll,
            )
        elif t == "plane":
            inst = create_plane_object(
                point=obj["point"],
                normal=obj["normal"],
                size=10.0,
                color=color,
                parent_collection=coll,
            )
        elif t == "polar_seafloor":
            inst = create_polar_seafloor_object(
                heights=obj.get("heights", []),
                r_min=float(obj.get("r_min", 0.0)),
                dr=float(obj.get("dr", 1.0)),
                beam_centers=obj.get("beam_centers", []),
                color=color,
                parent_collection=coll,
            )
        else:
            inst = None
            print(f"Unsupported object type: {t}")
            continue

        f_start = i * frames_per_scene + scene.frame_start
        f_end = f_start + frames_per_scene - 1
        animate_visibility(inst, f_start, f_end, default_start=scene.frame_start)

# --------- camera ----------
create_camera(location=(0, 23, -7), rotation_euler_deg=(-90, 90, 0))

# --------- light ----------
create_sun_light(location=(0, 0, 0))

# --------- viewport shading (UI only) ----------
setup_viewport_shading(
    shading_type="RENDERED", use_scene_lights=True, use_scene_world=True
)
