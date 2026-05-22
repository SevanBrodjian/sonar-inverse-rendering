import argparse
import os

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SonarHeightDataset
from .model import UNet

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def RMSE_cm(output, target):
    if isinstance(output, torch.Tensor):
        output = output.clone().detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.clone().detach().cpu().numpy()
    return np.sqrt(np.mean((output * 100.0 - target * 100.0) ** 2))


def plot_training_curves(train_losses, val_losses, checkpoint_dir):
    # Plot training curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss")
    plt.scatter(
        range(len(val_losses)), val_losses, color="red", label="Validation Loss"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.legend()
    plt.title("Training Curves")
    plt.savefig(os.path.join(checkpoint_dir, "training_curves.png"))
    plt.close()


def plot_training_curves_rmse(train_rmses, val_rmses, checkpoint_dir):
    # Plot training curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_rmses, label="Train RMSE")
    plt.scatter(range(len(val_rmses)), val_rmses, color="red", label="Validation RMSE")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.yscale("log")
    plt.legend()
    plt.title("Training Curves")
    plt.savefig(os.path.join(checkpoint_dir, "training_curves_rmse.png"))
    plt.close()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    total_rmse = 0.0
    num_batches = 0

    for sonar, target, amps in tqdm(dataloader, desc="Training", leave=False):
        sonar = sonar.to(device)
        target = target.to(device)

        # Forward pass
        optimizer.zero_grad()
        output = model(sonar)

        # Compute loss
        loss = criterion(output, target)

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        total_rmse += RMSE_cm(output, target)

    return total_loss / num_batches if num_batches > 0 else 0.0, (
        total_rmse / num_batches if num_batches > 0 else 0.0
    )


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    total_rmse = 0.0
    num_batches = 0

    with torch.no_grad():
        for sonar, target, amps in tqdm(dataloader, desc="Validation", leave=False):
            sonar = sonar.to(device)
            target = target.to(device)
            amps = amps.to(device)
            output = model(sonar)
            loss = criterion(output, target)

            total_loss += loss.item()
            num_batches += 1
            total_rmse += RMSE_cm(output, target)

    return total_loss / num_batches if num_batches > 0 else 0.0, (
        total_rmse / num_batches if num_batches > 0 else 0.0
    )


def save_checkpoint(model, optimizer, epoch, loss, checkpoint_dir, is_best=False):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }

    checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_latest.pth")
    torch.save(checkpoint, checkpoint_path)

    if is_best:
        best_path = os.path.join(checkpoint_dir, "checkpoint_best.pth")
        torch.save(checkpoint, best_path)


def load_checkpoint(model, optimizer, checkpoint_path):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    return epoch, loss


def visualize_prediction(model, dataloader, epoch, device, save_dir, num_samples=5):
    """Visualize predictions on validation samples"""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for i, (sonar, target, amps) in enumerate(dataloader):
            if i >= num_samples:
                break

            sonar = sonar.to(device)
            target = target.to(device)
            output = model(sonar)

            # Convert to numpy for visualization
            sonar_np = sonar[0, 0].cpu().numpy()
            target_np = target[0, 0].cpu().numpy()
            output_np = output[0, 0].cpu().numpy()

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

            axes[3].set_title(f"Abs Error {RMSE_cm(output_np, target_np):.2f} cm")
            axes[3].axis("off")

            plt.tight_layout()
            plt.savefig(
                os.path.join(save_dir, f"prediction_{epoch}_{i}.png"),
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train U-Net for sonar height regression"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./datasets",
        help="Root dataset directory containing in_dist_train/ and in_dist_val/ subdirectories",
    )
    parser.add_argument("--len_dataset", type=int, default=-1, help="Length of dataset")
    parser.add_argument(
        "--target-type",
        type=str,
        default="deviations_m",
        choices=["deviations_m", "deviations_rad", "actual_m", "actual_rad"],
        help="Type of target height map to regress",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--cartesian-height", type=int, default=290, help="Height of cartesian image"
    )
    parser.add_argument(
        "--cartesian-width", type=int, default=627, help="Width of cartesian image"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Resume from checkpoint"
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

    # Create dataset
    data_dir = args.data_dir.strip()
    train_dataset = SonarHeightDataset(
        data_dirs=os.path.join(data_dir, "in_dist_train"),
        target_type=args.target_type,
        cartesian_shape=(args.cartesian_height, args.cartesian_width),
        len_dataset=args.len_dataset,
    )
    val_dataset = SonarHeightDataset(
        data_dirs=os.path.join(data_dir, "in_dist_val"),
        target_type=args.target_type,
        cartesian_shape=(args.cartesian_height, args.cartesian_width),
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    print(
        f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}"
    )

    # Create model
    model = UNet(n_channels=1, n_classes=1, bilinear=True).to(device)

    # Loss function - MSE for regression
    criterion = nn.MSELoss()

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        start_epoch, _ = load_checkpoint(model, optimizer, args.resume)

    # Training loop
    train_losses = []
    val_losses = []
    train_rmses = []
    val_rmses = []
    for epoch in tqdm(range(start_epoch, args.epochs), desc="Epochs", leave=True):
        # print(f"\nEpoch {epoch + 1}/{args.epochs}")

        # Train
        train_loss, train_rmse = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        train_losses.append(train_loss)
        train_rmses.append(train_rmse)
        if epoch % 10 == 0:
            # Validate
            val_loss, val_rmse = validate(model, val_loader, criterion, device)

            # Update learning rate
            scheduler.step(val_loss)
        else:
            val_loss = None
            val_rmse = None

        val_losses.append(val_loss)
        val_rmses.append(val_rmse)

        if val_loss is not None:
            print(
                f"Train Loss: {train_loss:.6e}, RMSE: {train_rmse:.2f} cm, Val Loss: {val_loss:.6e}, RMSE: {val_rmse:.2f} cm"
            )

        # Save checkpoint
        is_best = val_loss is not None and val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        save_checkpoint(
            model, optimizer, epoch + 1, val_loss, args.checkpoint_dir, is_best
        )

        # Visualize predictions every 5 epochs
        # if (epoch) % 5 == 0:
        #     visualize_prediction(
        #         model,
        #         val_loader,
        #         epoch,
        #         device,
        #         os.path.join(args.checkpoint_dir, "visualizations"),
        #     )

        plot_training_curves(train_losses, val_losses, args.checkpoint_dir)
        plot_training_curves_rmse(train_rmses, val_rmses, args.checkpoint_dir)
        # if the last 5 training losses are the same to 4 significant digits, stop training
        if epoch > 10:
            if np.allclose(
                train_losses[-10:],
                train_losses[-10:][0],
                atol=1e-5 * train_losses[-10:][0],
            ):
                print("Training loss has converged, stopping training")
                break
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.6e}")


if __name__ == "__main__":
    main()
