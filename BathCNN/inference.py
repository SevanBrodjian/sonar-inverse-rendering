import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SonarHeightDataset
from .model import UNet


def RMSE_cm(output, target):
    if isinstance(output, torch.Tensor):
        output = output.clone().detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.clone().detach().cpu().numpy()
    return np.sqrt(np.mean((output * 100.0 - target * 100.0) ** 2))


def load_model(checkpoint_path, device):
    """Load model from checkpoint"""
    model = UNet(n_channels=1, n_classes=1, bilinear=True).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def predict(model, dataloader, device, save_dir, num_samples=None):
    """Generate predictions on dataset"""
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    predictions = []
    targets = []
    inputs = []
    amps = []

    with torch.no_grad():
        for i, (sonar, target, amp) in tqdm(
            enumerate(dataloader), desc="Predicting", leave=False, total=len(dataloader)
        ):
            if num_samples and i >= num_samples:
                break

            sonar = sonar.to(device)
            target = target.to(device)
            output = model(sonar)

            torch.save(output, os.path.join(save_dir, f"output_{i}.pt"))

            # Store results
            inputs.append(sonar.cpu().numpy())
            targets.append(target.cpu().numpy())
            predictions.append(output.cpu().numpy())
            amps.append(amp.cpu().numpy())

            # Visualize
            for j in range(sonar.shape[0]):
                sonar_np = sonar[j, 0].cpu().numpy()
                target_np = target[j, 0].cpu().numpy()
                output_np = output[j, 0].cpu().numpy()

                # Compute error
                mse = np.mean((target_np - output_np) ** 2)
                mae = np.mean(np.abs(target_np - output_np))
                min_val = np.min(target_np)
                max_val = np.max(target_np)

                rmse = RMSE_cm(output_np, target_np)
                rmse_norm = (rmse / amp[j].cpu().numpy()).item()
                # Create visualization
                fig, axes = plt.subplots(1, 4, figsize=(8, 5))
                axes[0].imshow(sonar_np, cmap="gray", origin="lower")
                axes[0].set_title("Input Sonar")
                axes[0].axis("off")

                # add colorbar to target_np
                im_target = axes[1].imshow(target_np, cmap="viridis", origin="lower")
                cbar = fig.colorbar(im_target, ax=axes[1])

                axes[1].set_title("GT Height")
                axes[1].axis("off")

                im_output = axes[2].imshow(output_np, cmap="viridis", origin="lower")
                cbar = fig.colorbar(im_output, ax=axes[2])

                axes[2].set_title("Pr Height")
                axes[2].axis("off")

                error = np.abs(output_np * 100.0 - target_np * 100.0)
                im_error = axes[3].imshow(error, cmap="hot", origin="lower")
                cbar = fig.colorbar(im_error, ax=axes[3])

                axes[3].set_title(f"Abs Error {rmse_norm:.2f} {rmse:.2f} cm")
                axes[3].axis("off")

                plt.tight_layout()
                plt.savefig(
                    os.path.join(save_dir, f"prediction_{i}_{j}.png"),
                    dpi=150,
                    bbox_inches="tight",
                )
                plt.close()

    return predictions, targets, inputs, amps


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with trained U-Net model"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--dont_save", action="store_true", help="Don't save predictions"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing sample.npz files",
    )
    parser.add_argument(
        "--target-type",
        type=str,
        default="deviations_m",
        choices=["deviations_m", "deviations_rad", "actual_m", "actual_rad"],
        help="Type of target height map",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument(
        "--cartesian-height", type=int, default=290, help="Height of cartesian image"
    )
    parser.add_argument(
        "--cartesian-width", type=int, default=627, help="Width of cartesian image"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./inference_results",
        help="Directory to save predictions",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples to process (default: all)",
    )
    parser.add_argument(
        "--specific-samples",
        nargs="+",
        default=None,
        help="Only process samples whose paths contain any of these substrings",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)",
    )

    args = parser.parse_args()

    # Setup device
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    # Create dataset
    dataset = SonarHeightDataset(
        data_dirs=args.data_dir,
        target_type=args.target_type,
        cartesian_shape=(args.cartesian_height, args.cartesian_width),
        specific_samples=args.specific_samples,
    )

    # Create data loader
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    print(f"Processing {len(dataset)} samples")

    # Generate predictions
    predictions, targets, inputs, amps = predict(
        model, dataloader, device, args.output_dir, args.num_samples
    )

    # Compute overall metrics
    all_predictions = np.concatenate(predictions, axis=0)
    all_targets = np.concatenate(targets, axis=0)
    all_amps = np.concatenate(amps, axis=0)
    error = all_targets * 100.0 - all_predictions * 100.0

    mse = np.mean(
        error**2,
    )
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(mse)
    rmse_norm = np.sqrt((error**2).mean(axis=-1).mean(axis=-1)) / all_amps
    rmse_norm = rmse_norm.mean()

    print("\nOverall Metrics: MSE, MAE, RMSE, RMSE Norm")
    print(
        f"[{args.checkpoint} & {mse:.6f} & {mae:.6f} & {rmse:.6f} & {rmse_norm*100:.3f}%]"
    )
    if not args.dont_save:
        with open("results.csv", "a") as f:
            f.write(
                f"{args.checkpoint}, {args.data_dir}, {mse:.6f}, {mae:.6f}, {rmse:.6f}, {rmse_norm:.6f}\n"
            )

    print(f"\nPredictions saved to {args.output_dir}")


if __name__ == "__main__":
    main()
