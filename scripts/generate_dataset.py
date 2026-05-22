import gc
import json
import os
import sys
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
from tqdm import tqdm

import sonar_rendering.utils as utils
from sonar_rendering import (
    Scene,
    build_renderer,
)
from sonar_rendering.utils.dset_helpers import (
    add_base_elevation,
    cartesian_perlin_deviation_radians,
    elev_radians_to_meters,
    get_max_plane,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
# For consistency with HoloOcean
sonar_cfg = {
    "name": "Simulation",
    "world": "",
    "main_agent": "auv0",
    "ticks_per_sec": -1,
    "frames_per_sec": False,
    "octree_min": -1,
    "octree_max": -1,
    "agents": [
        {
            "agent_name": "auv0",
            "agent_type": "HoveringAUV",
            "sensors": [
                {"sensor_type": "PoseSensor", "socket": "SonarSocket"},
                {
                    "sensor_type": "ImagingSonar",
                    "socket": "SonarSocket",
                    "Hz": 1,
                    "configuration": {
                        "RangeBins": 512,
                        "AzimuthBins": 48,
                        "RangeMin": 1,
                        "RangeMax": 5,
                        "InitOctreeRange": 10,
                        "ViewOctree": 20,
                        "Elevation": 14,
                        "Azimuth": 15,
                        "AzimuthStreaks": 0,
                        "ScaleNoise": False,
                        "AddSigma": 0.0,
                        "MultSigma": 0.0,
                        "RangeSigma": 0.0,
                        "MultiPath": True,
                    },
                },
            ],
            "control_scheme": -1,
            "location": -1,
            "rotation": -1,
        }
    ],
    "window_width": -1,
    "window_height": -1,
    "package_name": "",
    "InitOctreeRange": -1,
}
meta = {
    "num_x": -1,
    "num_y": -1,
    "grid_spacing_cm": -1,
    "height_units": "",
    "layout": "",
    "amplitude_cm": -1,
    "frequency": -1,
    "offset_x": -1,
    "offset_y": -1,
    "tag": "sample",
}


def log_uniform(a, b, size=None):
    return np.exp(np.random.uniform(np.log(a), np.log(b), size=size))


@torch.inference_mode()
def run_one_sample(export, tag):
    #### RANDOMIZE
    # Actual ranges used were checked empirically in get_sampling_bounds.ipynb
    azi = np.random.randint(10, 40)  # 8-20
    el = np.random.randint(20, 40)  # 8-20
    minR = np.random.uniform(1.5, 15)  # 0.5-5
    diffR = np.random.uniform(2, 7.5)
    maxR = minR + diffR  # 3.5-7.5
    binsA = int(np.random.choice([48]))
    binsR = int(np.random.choice([482]))
    coverage = np.random.uniform(0.75, 0.95)  # 0.6-0.95
    amp = np.random.uniform(1.0, 10.0)  # np.random.uniform(2.75, 15.0)
    freq = -1  # np.random.uniform(0.005, 0.09)
    resx = np.random.randint(3, 52)
    resy = max(np.random.randint(-20, 20) + resx, 3)

    #### GENERATE
    pad_front = 0

    beam_centers = torch.Tensor(np.linspace(-azi / 2, azi / 2, num=binsA))

    deviations_rad = cartesian_perlin_deviation_radians(
        min_range=minR,
        max_range=maxR,
        range_bins=int(binsR) + pad_front,
        beam_centers_deg=beam_centers,
        amp_cm=amp,
        freq=(resx, resy),
        plane_tilt_deg=0.0,
        pad_front=0,
        device="cpu",
    )

    #### DOUBLE FREQUENCY (not used)\
    # flat_plane_normal, flat_plane_point = utils.get_max_plane(minR, maxR, 0, azi)
    # amp = np.random.uniform(1.0, 5.0)  # np.random.uniform(2.75, 15.0)
    # resx = np.random.randint(12, 52)
    # resy = max(np.random.randint(-10, 10) + resx, 3)
    # # perlin_seafloor = utils.create_perlin_polar_seafloor(
    # #     minR,
    # #     maxR,
    # #     n_range=int(binsR),
    # #     beam_centers=beam_centers,
    # #     normal=flat_plane_normal,
    # #     point=flat_plane_point,
    # #     pad_front=pad_front,
    # #     scale=amp / 100.0,
    # #     res=(resx, resy),
    # # )
    # # deviations_rad += perlin_seafloor.heights.detach().cpu().clone()
    # deviations_rad += cartesian_perlin_deviation_radians(
    #     min_range=minR,
    #     max_range=maxR,
    #     range_bins=int(binsR) + pad_front,
    #     beam_centers_deg=beam_centers,
    #     amp_cm=amp,
    #     freq=(resx, resy),
    #     pad_front=0,
    #     plane_tilt_deg=0.0,
    #     device="cpu",
    # )

    plane_normal, plane_point = utils.get_max_plane(minR, maxR, el * coverage, azi)
    gt_seafloor = utils.create_flat_polar_seafloor(
        minR,
        maxR,
        n_range=int(binsR),
        beam_centers=beam_centers,
        normal=plane_normal,
        point=plane_point,
        differentiable=True,
        trainable=False,
        flat_reflectivity=False,
        pad_front=pad_front,
        alpha=4500,
        diffuse_exp=2.0,
        spec_kappa=0.2,
        spec_sigma_deg=5.0,
    )
    gt_seafloor.heights.add_(deviations_rad)
    gt_scene = Scene([gt_seafloor], differentiable=False)
    gt_renderer = build_renderer(
        "gaussian",
        scene=gt_scene,
        soundspeed=1450,
        min_range=minR,
        max_range=maxR,
        n_bins=binsR,
        n_az=binsA,
        n_el=binsR * 6,
        az_fov_deg=azi,
        el_fov_deg=el,
        spread_bins=0.5,
        beam_centers=beam_centers,
        attenuation=1e-2,
    ).to(device)
    gt_renderer.eval()
    gt_render = gt_renderer().detach()
    sonar_raw = gt_render.detach().cpu().contiguous().numpy()
    sonar = utils.process_sonar_img_normal(
        gt_render, minR, maxR, tvg_gamma=3.5, a_std=1.0, b_std=6.0
    )
    sonar_out = sonar.detach().cpu().contiguous().numpy()

    # delete immediately
    del gt_render, sonar
    torch.cuda.synchronize()

    #### EXPORT
    out_dir = os.path.abspath(os.path.join(export, tag))
    os.makedirs(out_dir, exist_ok=True)

    pitch, x_int = get_max_plane(minR, maxR, coverage * el, azi)  # from dset_helpers.py
    texture_config = {
        "amp": amp,
        "freq": freq,
        "resx": resx,
        "resy": resy,
        "pitch": pitch,
        "spacing": -1,
        "numx": -1,
        "numy": -1,
        "posx": x_int,
        "coverage": coverage,
        "plane_normal": plane_normal.detach().cpu().tolist(),
        "plane_point": plane_point.detach().cpu().tolist(),
    }
    sc = deepcopy(sonar_cfg)
    for s in sc["agents"][0]["sensors"]:
        if s["sensor_type"] == "ImagingSonar":
            s["configuration"].update(
                {
                    "Azimuth": azi,
                    "Elevation": el,
                    "RangeMin": minR,
                    "RangeMax": maxR,
                    "AzimuthBins": binsA,
                    "RangeBins": binsR + pad_front,
                }
            )
    sc["InitOctreeRange"] = maxR

    plane_point = (x_int, 0.0, 0.0)
    deviations_rad = deviations_rad.cpu().numpy()
    deviations_m = elev_radians_to_meters(
        deviations_rad, minR, maxR, binsR + pad_front, pitch
    )
    actual_m, actual_rad = add_base_elevation(
        deviations_m,
        deviations_rad,
        minR,
        maxR,
        binsR + pad_front,
        -azi / 2,
        azi / 2,
        binsA,
        pitch,
        x_int,
    )

    pose_out = np.eye(4, dtype=np.float32)
    pose_out[[0, 2], 3] = [x_int, -20]  # HoloOcean consistency

    arrays = {
        "sonar_raw": sonar_raw.astype(np.float32),
        "sonar": sonar_out.astype(np.float32),
        "pose": np.asarray(pose_out, dtype=np.float32),  # expected 4x4
        "deviations_m": np.asarray(deviations_m, dtype=np.float32),
        "deviations_rad": np.asarray(deviations_rad, dtype=np.float32),
        "actual_m": np.asarray(actual_m, dtype=np.float32),
        "actual_rad": np.asarray(actual_rad, dtype=np.float32),
    }

    npz_tmp = os.path.join(out_dir, "sample.tmp.npz")
    np.savez_compressed(npz_tmp, **arrays)
    os.replace(npz_tmp, os.path.join(out_dir, "sample.npz"))

    def _write_json_atomic(path, obj):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)

    _write_json_atomic(os.path.join(out_dir, "texture_config.json"), texture_config)
    _write_json_atomic(os.path.join(out_dir, "sonar_config.json"), sc)
    _write_json_atomic(os.path.join(out_dir, "meta.json"), meta)

    #### CLEAN
    try:
        gt_renderer.to("cpu")
    except Exception:
        pass

    # Delete large objects that may own CUDA memory
    for _obj in [
        gt_renderer,
        gt_scene,
        gt_seafloor,
        deviations_rad,
        beam_centers,
    ]:
        try:
            del _obj
        except NameError:
            pass

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Defaulting to 30 samples.")
        n_samples = 30
    else:
        n_samples = int(sys.argv[1])
    if len(sys.argv) == 3:
        export = sys.argv[2]
    else:
        print("Exporting to ./export")
        export = "./export"

    torch.backends.cudnn.benchmark = False
    os.makedirs(export, exist_ok=True)

    with tqdm(
        total=n_samples,
        desc="Samples",
        unit="sample",
        position=0,
        leave=True,
        dynamic_ncols=True,
        ascii=True,
    ) as p_samples:
        for i in range(n_samples):
            try:
                tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i:03d}"
                run_one_sample(export, tag)
            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    print("CUDA OOM")
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise
            p_samples.update(1)
