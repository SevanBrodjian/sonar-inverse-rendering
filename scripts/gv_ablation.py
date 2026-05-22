#!/usr/bin/env python3
import argparse
import gc
import json
import os
import time
from glob import glob

import matplotlib
import numpy as np
import torch
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.ioff()

import sonar_rendering.utils as utils
from sonar_rendering import Scene, build_renderer
from sonar_rendering.utils.dset_helpers import elev_radians_to_meters
from sonar_rendering.utils.rigid_rotation_pointcloud_helpers import aligned_3d_eval_cm

# ------------------------------ Constants ----------------------------------
GV_MIN_COVERAGE_LIST = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

DATASETS = [
    # (title_suffix, data_root)
    ("in_dist", "./datasets/in_dist_test"),
    ("holo", "./datasets/holoocean_standard"),
    ("rough", "./datasets/holoocean_rough_terrain"),
]


# ------------------------------ CLI ----------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Generic-viewpoint min-coverage ablation: evaluate inversion "
        "across a test_raw folder and log cm-scale 3D errors."
    )
    p.add_argument(
        "--data-root",
        type=str,
        default="./test_raw",
        help="Folder containing sample subdirectories (each with sample.npz + JSONs).",
    )  # Unused, gets overridden
    p.add_argument(
        "--out-dir", type=str, default="./eval_out", help="Where to save results."
    )
    p.add_argument(
        "--n-steps", type=int, default=100, help="Optimization steps per sample."
    )
    p.add_argument(
        "--generic-viewpoint", action="store_true", help="Randomize coverage per step."
    )  # Unused, gets overridden
    p.add_argument(
        "--oracle",
        action="store_true",
        help="Use dataset coverage (texture_cfg['coverage']).",
    )  # Unused, gets overridden
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Force device.",
    )
    return p.parse_args()


# ------------------------- Small utilities ---------------------------------
def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_imaging_sonar_cfg(sonar_config):
    for agent in sonar_config.get("agents", []):
        for s in agent.get("sensors", []):
            if s.get("sensor_type") == "ImagingSonar":
                return s.get("configuration", {})
    raise KeyError("ImagingSonar configuration not found")


@torch.inference_mode(False)
def process_sonar_img_simple(
    ech: torch.Tensor,  # [bins, az]
    min_range: float,
    max_range: float,
    *,
    eps: float = 1e-12,
    tvg_gamma: float = 3.2,
) -> torch.Tensor:
    B, _ = ech.shape
    device, dtype = ech.device, ech.dtype
    I = ech + eps
    R_bins = torch.linspace(min_range, max_range, B, device=device, dtype=dtype)
    tvg = (R_bins.clamp_min(1e-3) ** tvg_gamma)[:, None]
    return I * tvg


# --------------------------- Core per-sample eval ---------------------------
def evaluate_one_sample(
    sample_dir,
    device,
    n_steps,
    generic_viewpoint,
    oracle,
    tv_weight,
    learning_rate,
    gv_min_coverage,
):
    """
    Returns a tuple of cm-scale 3D metrics:
      rmse_cm, rmse_over_amp,
      mae_cm, mse_cm,
      rmse_norm_cm, rmse_norm_over_amp,
      mae_norm_cm, mse_norm_cm,
      chamfer_mean_cm, chamfer_rmse_cm
    """

    # --- Load sample artifacts ---
    arrays = np.load(os.path.join(sample_dir, "sample.npz"))
    sonar = arrays["sonar"]  # [range_bins, az_bins]
    dev_rad = arrays["deviations_rad"]

    sonar_cfg = _read_json(os.path.join(sample_dir, "sonar_config.json"))
    # Used for oracle and normalizing by amplitude:
    texture_cfg = _read_json(os.path.join(sample_dir, "texture_config.json"))

    cfg = _find_imaging_sonar_cfg(sonar_cfg)
    azi = float(cfg["Azimuth"])
    minR = float(cfg["RangeMin"])
    maxR = float(cfg["RangeMax"])
    binsR = int(cfg["RangeBins"])
    binsA = int(cfg["AzimuthBins"])
    el = float(cfg["Elevation"])

    # Free the npz handle ASAP
    arrays.close()

    # Move target to device and then free the numpy array
    device_t = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    target_processed = torch.from_numpy(sonar).to(device_t)
    del sonar

    # --- Build renderer + trainable seafloor offsets ---
    flat_plane_normal, flat_plane_point = utils.get_max_plane(minR, maxR, 0, azi)
    beam_centers = torch.tensor(
        np.linspace(-azi / 2, azi / 2, num=binsA), dtype=torch.float32
    )

    train_seafloor = utils.create_flat_polar_seafloor(
        minR,
        maxR,
        n_range=binsR,
        beam_centers=beam_centers,
        normal=flat_plane_normal,
        point=flat_plane_point,
        differentiable=True,
        trainable=False,
        flat_reflectivity=False,
        pad_front=0,
        alpha=4500,
        diffuse_exp=1.0,
        spec_kappa=0.0,
        spec_sigma_deg=5.0,
    )
    train_scene = Scene([train_seafloor], differentiable=True)

    renderer = build_renderer(
        mode="gaussian",
        scene=train_scene,
        soundspeed=1450,
        min_range=minR,
        max_range=maxR,
        spread_bins=0.5,
        n_bins=binsR,
        n_az=binsA,
        n_el=binsR * 6,
        az_fov_deg=azi,
        el_fov_deg=el,
        attenuation=0,
        beam_centers=beam_centers,
    ).to(device_t)

    az_scales = torch.nn.Parameter(torch.ones(binsA, device=device_t))

    train_seafloor.offsets = torch.nn.Parameter(
        torch.zeros_like(train_seafloor.heights, device=device_t)
    )

    optim = torch.optim.Adam(
        [
            {"params": train_seafloor.offsets, "lr": learning_rate},
            {"params": [az_scales], "lr": 1e-1},
        ]
    )
    warmup_steps_beampattern = 30
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lr_lambda=[
            lambda step: 1.0,
            lambda step: 0.0 if step < warmup_steps_beampattern else 1.0,
        ],
    )

    # ---- Optimization loop with a per-sample tqdm that resets each sample ----
    with tqdm(
        total=n_steps,
        desc=os.path.basename(sample_dir.rstrip(os.sep)),
        unit="step",
        leave=False,
        dynamic_ncols=True,
        ascii=True,
    ) as p_inner:
        for i in range(n_steps):
            if generic_viewpoint:
                coverage = (
                    np.random.random() * (0.975 - gv_min_coverage) + gv_min_coverage
                )  # Go *almost* to 100%
            elif oracle:
                coverage = float(texture_cfg["coverage"])
            else:
                coverage = 0.9

            # --- Build a fresh flat baseline at the chosen coverage (elevation FOV)
            flat_seafloor = utils.create_flat_polar_seafloor(
                minR,
                maxR,
                beam_centers=beam_centers,
                n_range=int(binsR),
                normal=utils.get_max_plane(minR, maxR, el * coverage, azi)[0],
                point=utils.get_max_plane(minR, maxR, el * coverage, azi)[1],
                pad_front=0,
            )

            base = flat_seafloor.heights.detach().to(
                train_seafloor.offsets.device, train_seafloor.offsets.dtype
            )
            # Keep heights differentiable w.r.t. offsets each step:
            train_seafloor.heights = base + train_seafloor.offsets

            # --- Forward / loss / step
            pred = renderer()

            # Display mapping & simple learned calibration
            pred_processed = utils.process_sonar_img_normal(
                pred, minR, maxR, tvg_gamma=3.5, a_std=1.0, b_std=6.0
            )
            pred_processed = pred_processed * az_scales[None, :]

            loss_recon = ((pred_processed - target_processed) ** 2).mean()

            # TV regularization on heights
            h = train_seafloor.heights
            tv_lambda = tv_weight
            dx = h[1:, :] - h[:-1, :]
            dy = h[:, 1:] - h[:, :-1]
            loss_tv = (dx.abs().mean() + dy.abs().mean()) * tv_lambda

            loss = loss_recon + loss_tv
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            scheduler.step()

            # keep the inner bar clean and informative
            p_inner.set_postfix(loss=float(loss_recon.detach().cpu()))
            p_inner.update(1)

            # --- cleanup per-iter to reduce transient VRAM spikes ---
            del (
                flat_seafloor,
                base,
                pred,
                pred_processed,
                h,
                dx,
                dy,
                loss_recon,
                loss_tv,
                loss,
            )
            if device_t == "cuda" and ((i + 1) % 20 == 0):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    # ---- Metrics (cm-scale) ----
    pred_offsets_rad = train_seafloor.offsets.detach().cpu().float()
    gt_dev_rad = torch.as_tensor(dev_rad, dtype=torch.float32).contiguous()

    # GT plane (used for both pred and gt alignment here)
    beam_centers_deg = beam_centers.detach().cpu().numpy()
    coverage = float(texture_cfg["coverage"])
    gt_plane_normal = (
        -utils.get_max_plane(minR, maxR, el * coverage, azi)[0].detach().cpu().numpy()
    )
    gt_plane_point = (
        -utils.get_max_plane(minR, maxR, el * coverage, azi)[1].detach().cpu().numpy()
    )

    # Bin-wise sanity values (unused downstream but preserved for parity)
    pred_cm = elev_radians_to_meters(pred_offsets_rad, minR, maxR, binsR, 0)
    gt_cm = elev_radians_to_meters(gt_dev_rad, minR, maxR, binsR, 0)
    rmse_rad_dev = (
        torch.sqrt(((pred_offsets_rad - gt_dev_rad) ** 2).mean()).item() * 100
    )
    rmse_dev = torch.sqrt(((pred_cm - gt_cm) ** 2).mean()).item() * 100

    # Aligned 3D metrics
    metrics, metrics_chamfer, *_ = aligned_3d_eval_cm(
        pred_dev_rad=pred_offsets_rad,
        gt_dev_rad=gt_dev_rad,
        pred_plane_normal=gt_plane_normal,
        pred_plane_point=gt_plane_point,
        gt_plane_normal=gt_plane_normal,
        gt_plane_point=gt_plane_point,
        minR=minR,
        maxR=maxR,
        binsR=binsR,
        beam_centers_deg=beam_centers_deg,
        el_fov_deg=el,
        translation_mode="plane_point",
    )

    # Pointwise 3D errors
    rmse_cm = metrics["rmse_3d_cm"]
    mae_cm = metrics["mae_3d_cm"]
    mse_cm = metrics["mse_3d_cm2"]
    # Plane-normal-projected errors
    rmse_norm_cm = metrics["rmse_normal_cm"]
    mae_norm_cm = metrics["mae_normal_cm"]
    mse_norm_cm = metrics["mse_normal_cm2"]
    # Chamfer
    chamfer_mean_cm = metrics_chamfer["chamfer_mean_cm"]
    chamfer_rmse_cm = metrics_chamfer["chamfer_rmse_cm"]

    # Amplitude-normalized variants
    amp = float(texture_cfg.get("amp", 1.0))
    denom = amp if amp != 0 else 1.0
    rmse_over_amp = rmse_cm / denom
    rmse_norm_over_amp = rmse_norm_cm / denom

    # Cleanup GPU memory pressure
    try:
        renderer.to("cpu")
    except Exception:
        pass
    del renderer, train_scene, train_seafloor

    # explicit clean-up
    del (
        target_processed,
        pred_offsets_rad,
        gt_dev_rad,
    )
    gc.collect()
    if device_t == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return (
        float(rmse_cm),
        float(rmse_over_amp),
        float(mae_cm),
        float(mse_cm),
        float(rmse_norm_cm),
        float(rmse_norm_over_amp),
        float(mae_norm_cm),
        float(mse_norm_cm),
        float(chamfer_mean_cm),
        float(chamfer_rmse_cm),
    )


# ------------------------------- Main --------------------------------------
def main():
    args = parse_args()
    args.generic_viewpoint = True
    args.oracle = False
    tv_lambda = 0.1
    learning_rate = 1e-4

    for gv_min_coverage in GV_MIN_COVERAGE_LIST:
        main_title = f"{gv_min_coverage}_"

        for ds_suffix, data_root in DATASETS:
            args.data_root = data_root
            title = main_title + f"_{ds_suffix}"

            device = args.device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"

            sample_dirs = sorted(
                d
                for d in glob(os.path.join(args.data_root, "*"))
                if os.path.isdir(d) and os.path.exists(os.path.join(d, "sample.npz"))
            )
            if not sample_dirs:
                raise SystemExit(f"No samples found under: {args.data_root}")

            running_rmse_cm_sum = 0.0
            running_rmse_over_amp_sum = 0.0
            running_mae_cm_sum = 0.0
            running_mse_cm_sum = 0.0

            running_rmse_norm_cm_sum = 0.0
            running_rmse_norm_over_amp_sum = 0.0
            running_mae_norm_cm_sum = 0.0
            running_mse_norm_cm_sum = 0.0

            running_chamfer_mean_cm_sum = 0.0
            running_chamfer_rmse_cm_sum = 0.0

            total_count = 0
            with tqdm(
                total=len(sample_dirs),
                desc="Evaluating",
                unit="sample",
                dynamic_ncols=True,
                ascii=True,
            ) as pbar:
                for idx, sdir in enumerate(sample_dirs, 1):
                    t0 = time.time()
                    try:
                        (
                            rmse_cm,
                            rmse_over_amp,
                            mae_cm,
                            mse_cm,
                            rmse_norm_cm,
                            rmse_norm_over_amp,
                            mae_norm_cm,
                            mse_norm_cm,
                            chamfer_mean_cm,
                            chamfer_rmse_cm,
                        ) = evaluate_one_sample(
                            sdir,
                            device=device,
                            n_steps=args.n_steps,
                            generic_viewpoint=args.generic_viewpoint,
                            oracle=args.oracle,
                            tv_weight=tv_lambda,
                            learning_rate=learning_rate,
                            gv_min_coverage=gv_min_coverage,
                        )
                        total_count += 1
                    except Exception as e:
                        tqdm.write(
                            f"\n!!!!\n!!!!\n!!!!\n[ERROR] {os.path.basename(sdir)}: {e}\n!!!!\n!!!!\n!!!!\n"
                        )
                        pbar.update(1)
                        # Try to free memory in case of OOM
                        gc.collect()
                        if device == "cuda":
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                        break  # FAIL LOUDLY
                    dt = time.time() - t0

                    running_rmse_cm_sum += rmse_cm
                    running_rmse_over_amp_sum += rmse_over_amp
                    running_mae_cm_sum += mae_cm
                    running_mse_cm_sum += mse_cm

                    running_rmse_norm_cm_sum += rmse_norm_cm
                    running_rmse_norm_over_amp_sum += rmse_norm_over_amp
                    running_mae_norm_cm_sum += mae_norm_cm
                    running_mse_norm_cm_sum += mse_norm_cm

                    running_chamfer_mean_cm_sum += chamfer_mean_cm
                    running_chamfer_rmse_cm_sum += chamfer_rmse_cm

                    if total_count > 0:
                        avg_rmse = running_rmse_cm_sum / total_count
                        avg_rmse_over_amp = running_rmse_over_amp_sum / total_count
                        avg_mae = running_mae_cm_sum / total_count
                        avg_mse = running_mse_cm_sum / total_count

                        avg_rmse_norm_cm = running_rmse_norm_cm_sum / total_count
                        avg_rmse_norm_over_amp = (
                            running_rmse_norm_over_amp_sum / total_count
                        )
                        avg_mae_norm_cm = running_mae_norm_cm_sum / total_count
                        avg_mse_norm_cm = running_mse_norm_cm_sum / total_count

                        avg_chamfer_mean_cm = running_chamfer_mean_cm_sum / total_count
                        avg_chamfer_rmse_cm = running_chamfer_rmse_cm_sum / total_count
                    else:
                        print("ERROR: Total count is <=0.")

                    tag = os.path.basename(sdir.rstrip(os.sep))
                    tqdm.write(
                        f"[{idx:04d}/{len(sample_dirs)}] {tag} | "
                        f"RMSE_cm={rmse_cm:.3f} | MAE_cm={mae_cm:.3f} | MSE_cm2={mse_cm:.3f} | "
                        f"RMSE/amp={rmse_over_amp:.4f} | "
                        f"RMSEn_cm={rmse_norm_cm:.3f} | MAEn_cm={mae_norm_cm:.3f} | MSEn_cm2={mse_norm_cm:.3f} | "
                        f"RMSEn/amp={rmse_norm_over_amp:.4f} | "
                        f"ChamferMean_cm={chamfer_mean_cm:.3f} | ChamferRMSE_cm={chamfer_rmse_cm:.3f} | "
                        f"{dt:.2f}s"
                    )

                    pbar.set_postfix(
                        avg_rmse_cm=f"{avg_rmse:.3f}",
                        avg_rmse_over_amp=f"{avg_rmse_over_amp:.4f}",
                        avg_mae_cm=f"{avg_mae:.3f}",
                        avg_mse_cm2=f"{avg_mse:.3f}",
                        avg_rmse_norm_cm=f"{avg_rmse_norm_cm:.3f}",
                        avg_rmse_norm_over_amp=f"{avg_rmse_norm_over_amp:.4f}",
                        avg_mae_norm_cm=f"{avg_mae_norm_cm:.3f}",
                        avg_mse_norm_cm2=f"{avg_mse_norm_cm:.3f}",
                        avg_chamfer_mean_cm=f"{avg_chamfer_mean_cm:.3f}",
                        avg_chamfer_rmse_cm=f"{avg_chamfer_rmse_cm:.3f}",
                    )
                    pbar.update(1)

            N = total_count
            print("\nFinal Averages:")
            print(f"  Average RMSE (cm): {running_rmse_cm_sum / N:.3f}")
            print(f"  Average MAE  (cm): {running_mae_cm_sum / N:.3f}")
            print(f"  Average MSE  (cm^2): {running_mse_cm_sum / N:.3f}")
            print(f"  Average RMSE/amp : {running_rmse_over_amp_sum / N:.4f}")
            print(f"  Average RMSEn (cm): {running_rmse_norm_cm_sum / N:.3f}")
            print(f"  Average MAEn  (cm): {running_mae_norm_cm_sum / N:.3f}")
            print(f"  Average MSEn  (cm^2): {running_mse_norm_cm_sum / N:.3f}")
            print(f"  Average RMSEn/amp : {running_rmse_norm_over_amp_sum / N:.4f}")
            print(f"  Average ChamferMean (cm): {running_chamfer_mean_cm_sum / N:.3f}")
            print(f"  Average ChamferRMSE (cm): {running_chamfer_rmse_cm_sum / N:.3f}")

            results = {
                "Average_RMSE_cm": round(running_rmse_cm_sum / N, 3),
                "Average_RMSE_over_amp": round(running_rmse_over_amp_sum / N, 4),
                "Average_MAE_cm": round(running_mae_cm_sum / N, 3),
                "Average_MSE_cm2": round(running_mse_cm_sum / N, 3),
                "Average_RMSE_norm_cm": round(running_rmse_norm_cm_sum / N, 3),
                "Average_RMSE_norm_over_amp": round(
                    running_rmse_norm_over_amp_sum / N, 4
                ),
                "Average_MAE_norm_cm": round(running_mae_norm_cm_sum / N, 3),
                "Average_MSE_norm_cm2": round(running_mse_norm_cm_sum / N, 3),
                "Average_Chamfer_mean_cm": round(running_chamfer_mean_cm_sum / N, 3),
                "Average_Chamfer_rmse_cm": round(running_chamfer_rmse_cm_sum / N, 3),
            }

            os.makedirs(args.out_dir, exist_ok=True)
            json_path = os.path.join(args.out_dir, f"{title}.json")

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

            print(f"\nSaved results to {json_path}")


if __name__ == "__main__":
    main()
