from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from sonar_rendering.render.objects.plane import Plane
from sonar_rendering.render.objects.polar_seafloor import PolarSeafloor
from sonar_rendering.render.objects.sphere import Sphere
from sonar_rendering.render.scene import Scene

blender = "/home/sevan/apps/blender-4.5.2/blender"


def scene_to_dict(scene: Scene) -> Dict[str, Any]:
    """
    Convert a Scene into a plain dict for JSON serialization.
    """
    objs = []
    for obj in scene.objects:
        if isinstance(obj, Sphere):
            objs.append(
                {
                    "type": "sphere",
                    "center": obj.center.detach().cpu().tolist(),
                    "radius": float(obj.radius),
                    "reflectivity": float(obj.reflectivity),
                    "color": list(obj.color),
                }
            )
        elif isinstance(obj, Plane):
            objs.append(
                {
                    "type": "plane",
                    "normal": obj.normal.detach().cpu().tolist(),
                    "point": obj.point.detach().cpu().tolist(),
                    "reflectivity": float(obj.reflectivity),
                    "color": list(obj.color),
                }
            )
        elif isinstance(obj, PolarSeafloor):
            objs.append(polar_seafloor_to_dict(obj))
        else:
            raise TypeError(f"Unsupported object type: {type(obj)}")
    return {"objects": objs}


def scene_to_json_file(scene: Scene, path: str) -> None:
    """
    Dump the scene dict to a JSON file at `path`.
    """
    with open(path, "w") as f:
        json.dump(scene_to_dict(scene), f, indent=2)


def render_with_blender(scene, path="scene.json"):
    # Serialize scene to file
    scene_to_json_file(scene, path)
    script_path = Path(__file__).parent / "blender_render_script.py"
    script_path = script_path.resolve()
    subprocess.run(
        [
            blender,
            "--python-use-system-env",
            "--factory-startup",
            "--python",
            str(script_path),
            "--",
            path,
        ],
        check=True,
    )


def sphere_to_dict(sphere: Sphere) -> Dict[str, Any]:
    return {
        "type": "sphere",
        "center": sphere.center.detach().cpu().tolist(),
        "radius": float(sphere.radius),
        "reflectivity": float(sphere.reflectivity),
        "color": list(sphere.color),
    }


def polar_seafloor_to_dict(seafloor: PolarSeafloor) -> Dict[str, Any]:
    """
    Serialize a PolarSeafloor where heights are elevation angles (radians)
    sampled on a grid over (range r, azimuth). We pass beam centers explicitly.
    """
    return {
        "type": "polar_seafloor",
        "heights": seafloor.heights.detach().cpu().tolist(),
        "r_min": float(seafloor.r_min),
        "dr": float(seafloor.dr),
        "beam_centers": seafloor.beam_centers.detach().cpu().tolist(),
        "color": list(seafloor.color),
    }


def scenes_sequence_to_json_file(
    scenes: List[Scene],
    path: str,
    fps: int = 24,
    seconds_per_scene: float = 1.0,
) -> None:
    """
    Serialize a sequence of scenes plus a persistent target sphere, and playback params.
    """
    frames = [scene_to_dict(s) for s in scenes]
    data = {
        "frames": frames,  # list of {"objects": [...]}
        "fps": int(fps),
        "seconds_per_scene": float(seconds_per_scene),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def render_sequence_with_blender(
    scenes: List[Scene],
    path: str = "scene_sequence.json",
    fps: int = 24,
    seconds_per_scene: float = 1.0,
):
    """
    Write `scene_sequence.json` and drive Blender with a dedicated sequence script.
    """
    scenes_sequence_to_json_file(
        scenes=scenes,
        path=path,
        fps=fps,
        seconds_per_scene=seconds_per_scene,
    )
    script_path = Path(__file__).parent / "blender_render_sequence_script.py"
    script_path = script_path.resolve()
    subprocess.run(
        [blender, "--factory-startup", "--python", str(script_path), "--", path],
        check=True,
    )
