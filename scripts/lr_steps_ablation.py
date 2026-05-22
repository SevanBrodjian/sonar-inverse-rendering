#!/usr/bin/env python3
import argparse
import gc
import json
import math
import os
import time
from glob import glob

import matplotlib
import numpy as np
import torch
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.ioff()  # ensure non-interactive backend is quiet

# ---- Your helpers (assumed available) ----
import sonar_rendering.utils as utils
from sonar_rendering import Scene, build_renderer
from sonar_rendering.utils.dset_helpers import (
    elev_radians_to_meters,
    plot_error_diagnostics,
    polar_to_cartesian,  # use this consistently for target & recon
    scatter_pred_heights,
)
from sonar_rendering.utils.rigid_rotation_pointcloud_helpers import aligned_3d_eval_cm

# ------------------------------ Constants ----------------------------------
# Steps at which we log metrics during optimization
STEPS_LIST = [1, 5, 25, 50, 75, 100, 150, 200, 300, 400, 500]
# Learning rates to sweep
LR_LIST = [1e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3]


# ------------------------------ CLI ----------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate inversion across a test_raw folder and log cm-scale errors."
    )
    p.add_argument(
        "--data-root",
        type=str,
        default="./datasets/in_dist_test",
        help="Folder containing sample subdirectories (each with sample.npz + JSONs).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="./eval_out",
        help="Where to save figures/results.",
    )
    p.add_argument(
        "--n-steps", type=int, default=400, help="Optimization steps per sample (max)."
    )
    p.add_argument(
        "--generic-viewpoint", action="store_true", help="Randomize coverage per step."
    )
    p.add_argument(
        "--holoocean", action="store_true", help="Alters processing for HoloOcean data."
    )
    p.add_argument(
        "--oracle",
        action="store_true",
        help="Use dataset coverage (texture_cfg['coverage']).",
    )
    p.add_argument(
        "--save-every", type=int, default=10, help="Save plots every N samples."
    )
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
    k_log: float = 1.0,
    beta: float = 50.0,
    a_std: float = 1.5,
    b_std: float = 2.5,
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
    save_plots,
    out_dir,
    holo,
    tv_weight,
    learning_rate=1e-4,
    gv_min_coverage=0.6,
    steps_checkpoints=None,
):
    """
    Returns:
      metrics_by_step: dict[int, tuple] where each tuple is the cm-scale 3D metrics
          (rmse_cm, rmse_over_amp,
           mae_cm, mse_cm,
           rmse_norm_cm, rmse_norm_over_amp,
           mae_norm_cm, mse_norm_cm,
           chamfer_mean_cm, chamfer_rmse_cm)
      saved_files (list of paths)
    """
    if steps_checkpoints is None:
        steps_checkpoints = []
    steps_checkpoints = sorted(set(steps_checkpoints))
    checkpoints_set = set(steps_checkpoints)

    saved = []
    device_t = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"

    # --- Load sample artifacts ---
    arrays = np.load(os.path.join(sample_dir, "sample.npz"))
    sonar = arrays["sonar"]  # [range_bins, az_bins]
    dev_rad = arrays["deviations_rad"]
    # (Other arrays available but unused)
    texture_cfg = _read_json(os.path.join(sample_dir, "texture_config.json"))
    sonar_cfg = _read_json(os.path.join(sample_dir, "sonar_config.json"))
    _ = _read_json(os.path.join(sample_dir, "meta.json"))

    cfg = _find_imaging_sonar_cfg(sonar_cfg)
    azi = float(cfg["Azimuth"])
    minR = float(cfg["RangeMin"])
    maxR = float(cfg["RangeMax"])
    binsR = int(cfg["RangeBins"])
    binsA = int(cfg["AzimuthBins"])
    el = float(cfg["Elevation"])

    # --- Warp target to Cartesian for visualization ---
    target_img = polar_to_cartesian(sonar, minR, maxR, -azi / 2.0, azi / 2.0, 290, 627)
    # Move target to device and then free the numpy array
    target_processed = torch.from_numpy(sonar).to(device_t)
    del sonar
    if holo:
        target_img = target_img * 3
        # target_processed = target_processed * 3

    # Free the npz handle ASAP
    arrays.close()

    # Ground-truth geometry in cm for metrics / plots
    gt_dev_rad = torch.as_tensor(dev_rad, dtype=torch.float32).contiguous()
    gt_cm = elev_radians_to_meters(gt_dev_rad, minR, maxR, binsR, 0) * 100.0
    amp = float(texture_cfg.get("amp", 1.0))
    denom = amp if amp != 0 else 1.0

    # --- Build renderer + trainable seafloor offsets ---
    flat_plane_normal, flat_plane_point = utils.get_max_plane(minR, maxR, 0, azi)
    beam_centers = torch.tensor(
        np.linspace(-azi / 2, azi / 2, num=binsA), dtype=torch.float32
    )
    beam_centers_deg = beam_centers.detach().cpu().numpy()

    # GT plane for aligned 3D metrics (computed once per sample)
    gt_coverage = float(texture_cfg["coverage"])
    gt_plane_normal = (
        -utils.get_max_plane(minR, maxR, el * gt_coverage, azi)[0]
        .detach()
        .cpu()
        .numpy()
    )
    gt_plane_point = (
        -utils.get_max_plane(minR, maxR, el * gt_coverage, azi)[1]
        .detach()
        .cpu()
        .numpy()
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

    # Polynomial + az_scales
    H, _ = target_processed.shape
    rows = torch.arange(H, dtype=torch.float32, device=device_t) / H
    polynomial_params = torch.nn.Parameter(
        torch.tensor([0.0, 0.0, 0.0, 1.0], device=device_t)
    )
    az_scales = torch.nn.Parameter(torch.ones(binsA, device=device_t))

    train_seafloor.offsets = torch.nn.Parameter(
        torch.zeros_like(train_seafloor.heights, device=device_t)
    )

    optim = torch.optim.Adam(
        [
            {"params": train_seafloor.offsets, "lr": learning_rate},
            {"params": [az_scales, polynomial_params], "lr": 1e-1},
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

    recon_img = None
    metrics_by_step = {}

    def compute_metrics_for_current_offsets():
        # Aligned 3D metrics (same logic as scripts/evaluation.py)
        pred_offsets_rad = train_seafloor.offsets.detach().cpu().float()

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
        rmse_cm = float(metrics["rmse_3d_cm"])
        mae_cm = float(metrics["mae_3d_cm"])
        mse_cm = float(metrics["mse_3d_cm2"])
        # Plane-normal-projected errors
        rmse_norm_cm = float(metrics["rmse_normal_cm"])
        mae_norm_cm = float(metrics["mae_normal_cm"])
        mse_norm_cm = float(metrics["mse_normal_cm2"])
        # Chamfer
        chamfer_mean_cm = float(metrics_chamfer["chamfer_mean_cm"])
        chamfer_rmse_cm = float(metrics_chamfer["chamfer_rmse_cm"])

        # Amplitude-normalized variants
        rmse_over_amp = rmse_cm / denom
        rmse_norm_over_amp = rmse_norm_cm / denom

        return (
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
            step_idx = i + 1

            if generic_viewpoint:
                coverage = (
                    np.random.random() * (0.95 - gv_min_coverage) + gv_min_coverage
                )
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
            a, b, c, d = polynomial_params
            scales = a * rows**3 + b * rows**2 + c * rows + d
            pred_processed = pred_processed * az_scales[None, :]  # * scales[:, None]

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

            # Save recon image for final step (for visualization only)
            if save_plots and (step_idx == n_steps):
                with torch.no_grad():
                    recon_img = polar_to_cartesian(
                        pred_processed.detach().cpu().numpy(),
                        minR,
                        maxR,
                        -azi / 2,
                        azi / 2,
                        out_width=290,
                        out_height=627,
                    )

            # Checkpoint metrics
            if step_idx in checkpoints_set:
                metrics_by_step[step_idx] = compute_metrics_for_current_offsets()

            # keep the inner bar clean and informative
            p_inner.set_postfix(loss=float(loss_recon.detach().cpu()))
            p_inner.update(1)

            # --- cleanup per-iter to reduce transient VRAM spikes ---
            del (
                flat_seafloor,
                base,
                pred,
                pred_processed,
                scales,
                h,
                dx,
                dy,
                loss_recon,
                loss_tv,
                loss,
            )
            if device_t == "cuda" and (step_idx % 20 == 0):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    # ---- Save plots if requested ----
    if save_plots:
        os.makedirs(out_dir, exist_ok=True)
        tag = os.path.basename(sample_dir.rstrip(os.sep))
        fig_dir = os.path.join(out_dir, tag)
        os.makedirs(fig_dir, exist_ok=True)

        # 1) Target vs Recon vs Error
        last = recon_img if recon_img is not None else target_img * 0
        rmse_pix = math.sqrt(((last - target_img) ** 2).mean())

        plt.close("all")
        fig, ax = plt.subplots(1, 3, figsize=(14, 16))
        ax[0].set_title("Target")
        ax[0].imshow(target_img, cmap="gray", origin="lower", vmin=0, vmax=1.0)
        ax[0].axis("off")

        ax[1].set_title(f"Reconstruction @ step {n_steps}")
        ax[1].imshow(last, cmap="gray", origin="lower", vmin=0, vmax=1.0)
        ax[1].axis("off")

        stacked = np.stack(
            [
                np.clip(last - target_img, a_min=0, a_max=None),
                np.zeros_like(target_img),
                np.clip(target_img - last, a_min=0, a_max=None),
            ],
            axis=-1,
        )
        ax[2].set_title(f"Error (display), RMSE={rmse_pix:.3f}")
        ax[2].imshow(stacked[::-1])
        ax[2].axis("off")

        p1 = os.path.join(fig_dir, "reconstruction_panels.png")
        fig.tight_layout()
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(p1)

        # 2) Scatter — save the figure actually drawn by the helper
        plt.close("all")
        # recompute pred_cm and gt_cm for scatter
        pred_offsets_rad = train_seafloor.offsets.detach().cpu().float()
        pred_cm = elev_radians_to_meters(pred_offsets_rad, minR, maxR, binsR, 0) * 100.0

        scatter_pred_heights(pred_cm.cpu().numpy(), gt_cm.cpu().numpy())
        fig_scatter = plt.gcf()
        p2 = os.path.join(fig_dir, "scatter.png")
        fig_scatter.tight_layout()
        fig_scatter.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close(fig_scatter)
        saved.append(p2)

        # 3) Error diagnostics — same pattern
        plt.close("all")
        plot_error_diagnostics(pred_cm.cpu().numpy(), gt_cm.cpu().numpy())
        fig_diag = plt.gcf()
        p3 = os.path.join(fig_dir, "error_diagnostics.png")
        fig_diag.tight_layout()
        fig_diag.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close(fig_diag)
        saved.append(p3)

    # Cleanup GPU memory pressure
    try:
        renderer.to("cpu")
    except Exception:
        pass
    del renderer, train_scene, train_seafloor

    # explicit clean-up
    del target_processed, gt_cm, target_img, recon_img
    gc.collect()
    if device_t == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return metrics_by_step, saved


# ------------------------------- Main --------------------------------------
def main():
    args = parse_args()

    # Only keep checkpoints that are <= n_steps
    steps_list = [s for s in STEPS_LIST if s <= args.n_steps]
    tv_lambda = 0.1

    for lr in LR_LIST:
        title = f"results_{lr}"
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

        # Per-step accumulators (mirrors metric set used in scripts/evaluation.py)
        step_sums = {
            s: {
                "rmse_cm": 0.0,
                "rmse_over_amp": 0.0,
                "mae_cm": 0.0,
                "mse_cm": 0.0,
                "rmse_norm_cm": 0.0,
                "rmse_norm_over_amp": 0.0,
                "mae_norm_cm": 0.0,
                "mse_norm_cm": 0.0,
                "chamfer_mean_cm": 0.0,
                "chamfer_rmse_cm": 0.0,
                "count": 0,
            }
            for s in steps_list
        }

        with tqdm(
            total=len(sample_dirs),
            desc=f"Evaluating (lr={lr})",
            unit="sample",
            dynamic_ncols=True,
            ascii=True,
        ) as pbar:
            for idx, sdir in enumerate(sample_dirs, 1):
                save_plots = (args.save_every > 0) and (idx % args.save_every == 0)
                t0 = time.time()
                try:
                    metrics_by_step, saved_files = evaluate_one_sample(
                        sdir,
                        device=device,
                        n_steps=args.n_steps,
                        generic_viewpoint=args.generic_viewpoint,
                        oracle=args.oracle,
                        save_plots=False,
                        out_dir=args.out_dir,
                        holo=args.holoocean,
                        tv_weight=tv_lambda,
                        learning_rate=lr,
                        steps_checkpoints=steps_list,
                        gv_min_coverage=0.65,
                    )
                except Exception as e:
                    tqdm.write(f"[ERROR] {os.path.basename(sdir)}: {e}")
                    pbar.update(1)
                    # Try to free memory in case of OOM
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    continue
                dt = time.time() - t0

                # Update per-step stats
                for step_val, metrics in metrics_by_step.items():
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
                    ) = metrics
                    acc = step_sums[step_val]
                    acc["rmse_cm"] += rmse_cm
                    acc["rmse_over_amp"] += rmse_over_amp
                    acc["mae_cm"] += mae_cm
                    acc["mse_cm"] += mse_cm
                    acc["rmse_norm_cm"] += rmse_norm_cm
                    acc["rmse_norm_over_amp"] += rmse_norm_over_amp
                    acc["mae_norm_cm"] += mae_norm_cm
                    acc["mse_norm_cm"] += mse_norm_cm
                    acc["chamfer_mean_cm"] += chamfer_mean_cm
                    acc["chamfer_rmse_cm"] += chamfer_rmse_cm
                    acc["count"] += 1

                tag = os.path.basename(sdir.rstrip(os.sep))
                # Print last checkpoint metrics for this sample for a quick view
                if metrics_by_step:
                    max_step = max(metrics_by_step.keys())
                    (
                        rmse_cm_last,
                        rmse_over_amp_last,
                        mae_cm_last,
                        mse_cm_last,
                        rmse_norm_cm_last,
                        rmse_norm_over_amp_last,
                        mae_norm_cm_last,
                        mse_norm_cm_last,
                        chamfer_mean_cm_last,
                        chamfer_rmse_cm_last,
                    ) = metrics_by_step[max_step]
                    tqdm.write(
                        f"[{idx:04d}/{len(sample_dirs)}] {tag} | "
                        f"last_step={max_step} | "
                        f"RMSE_cm={rmse_cm_last:.3f} | MAE_cm={mae_cm_last:.3f} | MSE_cm2={mse_cm_last:.3f} | "
                        f"RMSE/amp={rmse_over_amp_last:.4f} | "
                        f"RMSEn_cm={rmse_norm_cm_last:.3f} | MAEn_cm={mae_norm_cm_last:.3f} | MSEn_cm2={mse_norm_cm_last:.3f} | "
                        f"RMSEn/amp={rmse_norm_over_amp_last:.4f} | "
                        f"ChamferMean_cm={chamfer_mean_cm_last:.3f} | ChamferRMSE_cm={chamfer_rmse_cm_last:.3f} | "
                        f"{dt:.2f}s"
                    )

                if save_plots and saved_files:
                    for pth in saved_files:
                        tqdm.write(f"  saved: {pth}")

                # For the tqdm postfix, show averages at the max checkpoint so far
                if steps_list:
                    max_ckpt = max(steps_list)
                    acc_max = step_sums[max_ckpt]
                    n = acc_max["count"]
                    if n > 0:
                        pbar.set_postfix(
                            step=max_ckpt,
                            avg_rmse_cm=f"{acc_max['rmse_cm'] / n:.3f}",
                            avg_rmse_over_amp=f"{acc_max['rmse_over_amp'] / n:.4f}",
                            avg_mae_cm=f"{acc_max['mae_cm'] / n:.3f}",
                            avg_mse_cm2=f"{acc_max['mse_cm'] / n:.3f}",
                            avg_rmse_norm_cm=f"{acc_max['rmse_norm_cm'] / n:.3f}",
                            avg_rmse_norm_over_amp=f"{acc_max['rmse_norm_over_amp'] / n:.4f}",
                            avg_mae_norm_cm=f"{acc_max['mae_norm_cm'] / n:.3f}",
                            avg_mse_norm_cm2=f"{acc_max['mse_norm_cm'] / n:.3f}",
                            avg_chamfer_mean_cm=f"{acc_max['chamfer_mean_cm'] / n:.3f}",
                            avg_chamfer_rmse_cm=f"{acc_max['chamfer_rmse_cm'] / n:.3f}",
                        )

                pbar.update(1)

        # Build results dict per step
        results = {}
        print("\nFinal Averages (per step):")
        for s in sorted(steps_list):
            acc = step_sums[s]
            if acc["count"] == 0:
                continue
            N = acc["count"]
            avg_rmse = acc["rmse_cm"] / N
            avg_rmse_over_amp = acc["rmse_over_amp"] / N
            avg_mae = acc["mae_cm"] / N
            avg_mse = acc["mse_cm"] / N
            avg_rmse_norm_cm = acc["rmse_norm_cm"] / N
            avg_rmse_norm_over_amp = acc["rmse_norm_over_amp"] / N
            avg_mae_norm_cm = acc["mae_norm_cm"] / N
            avg_mse_norm_cm = acc["mse_norm_cm"] / N
            avg_chamfer_mean_cm = acc["chamfer_mean_cm"] / N
            avg_chamfer_rmse_cm = acc["chamfer_rmse_cm"] / N

            print(f"  Step {s}:")
            print(f"    Average RMSE (cm): {avg_rmse:.3f}")
            print(f"    Average MAE  (cm): {avg_mae:.3f}")
            print(f"    Average MSE  (cm^2): {avg_mse:.3f}")
            print(f"    Average RMSE/amp : {avg_rmse_over_amp:.4f}")
            print(f"    Average RMSEn (cm): {avg_rmse_norm_cm:.3f}")
            print(f"    Average MAEn  (cm): {avg_mae_norm_cm:.3f}")
            print(f"    Average MSEn  (cm^2): {avg_mse_norm_cm:.3f}")
            print(f"    Average RMSEn/amp : {avg_rmse_norm_over_amp:.4f}")
            print(f"    Average ChamferMean (cm): {avg_chamfer_mean_cm:.3f}")
            print(f"    Average ChamferRMSE (cm): {avg_chamfer_rmse_cm:.3f}")

            results[str(s)] = {
                "Average_RMSE_cm": round(avg_rmse, 3),
                "Average_RMSE_over_amp": round(avg_rmse_over_amp, 4),
                "Average_MAE_cm": round(avg_mae, 3),
                "Average_MSE_cm2": round(avg_mse, 3),
                "Average_RMSE_norm_cm": round(avg_rmse_norm_cm, 3),
                "Average_RMSE_norm_over_amp": round(avg_rmse_norm_over_amp, 4),
                "Average_MAE_norm_cm": round(avg_mae_norm_cm, 3),
                "Average_MSE_norm_cm2": round(avg_mse_norm_cm, 3),
                "Average_Chamfer_mean_cm": round(avg_chamfer_mean_cm, 3),
                "Average_Chamfer_rmse_cm": round(avg_chamfer_rmse_cm, 3),
                "Num_samples": N,
            }

        os.makedirs(args.out_dir, exist_ok=True)
        json_path = os.path.join(args.out_dir, f"{title}.json")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print(f"\nSaved results to {json_path}")


if __name__ == "__main__":
    main()
