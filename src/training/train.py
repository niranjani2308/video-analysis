"""Training script for video anomaly detection Autoencoder."""
import os
import sys
import argparse
import json
import glob
from typing import Dict, Any, List
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.logger import get_logger
from src.utils.reproducibility import set_seed
from src.datasets.synthetic_generator import create_synthetic_video
from src.datasets.dataset_split import VideoSplitter
from src.datasets.dataset_loader import VideoFrameDataset
from src.models.autoencoder import ConvAutoencoder, save_checkpoint

logger = get_logger("train")


def ensure_sample_data(raw_dir: str, num_samples: int = 6) -> List[str]:
    """Ensure at least num_samples normal videos exist in raw_dir for training."""
    os.makedirs(raw_dir, exist_ok=True)
    existing = glob.glob(os.path.join(raw_dir, "normal_*.mp4")) + glob.glob(os.path.join(raw_dir, "normal_*.avi"))
    if len(existing) >= num_samples:
        return existing

    logger.info("Generating %d synthetic benign videos for training...", num_samples)
    created = []
    for i in range(1, num_samples + 1):
        path = os.path.join(raw_dir, f"normal_clip_{i:02d}.mp4")
        if not os.path.exists(path):
            create_synthetic_video(path, duration_sec=3.0, fps=15)
        created.append(path)
    return created


def train(config_path: str = "configs/training.yaml"):
    """Execute complete training pipeline according to configuration."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Training config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["training"]

    seed = cfg.get("seed", 42)
    set_seed(seed)

    device_str = cfg.get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Load dataset & model configs if present
    dataset_cfg_path = "configs/dataset.yaml"
    if os.path.exists(dataset_cfg_path):
        with open(dataset_cfg_path, "r", encoding="utf-8") as f:
            dataset_cfg = yaml.safe_load(f)["dataset"]
    else:
        dataset_cfg = {"data_dirs": {"raw": "data/raw", "splits": "data/splits"}, "target_fps": 5, "frame_size": [128, 128]}

    raw_dir = dataset_cfg["data_dirs"]["raw"]
    splits_dir = dataset_cfg["data_dirs"]["splits"]

    # Gather or generate benign video clips
    video_paths = ensure_sample_data(raw_dir, num_samples=6)

    # Disjoint video split
    splitter = VideoSplitter(
        val_ratio=cfg.get("val_split_ratio", 0.2),
        test_ratio=cfg.get("test_split_ratio", 0.2),
        seed=seed
    )
    manifest_path = os.path.join(splits_dir, "manifest.json")
    split_manifest = splitter.split_videos(video_paths, output_manifest_path=manifest_path)

    train_videos = [item["path"] for item in split_manifest["splits"]["train"]]
    val_videos = [item["path"] for item in split_manifest["splits"]["val"]]

    logger.info("Video splits: Train=%d videos, Val=%d videos", len(train_videos), len(val_videos))

    frame_size = tuple(dataset_cfg.get("frame_size", [128, 128]))
    target_fps = dataset_cfg.get("target_fps", 5.0)

    train_dataset = VideoFrameDataset(train_videos, target_fps=target_fps, frame_size=frame_size)
    val_dataset = VideoFrameDataset(val_videos, target_fps=target_fps, frame_size=frame_size)

    batch_size = cfg.get("batch_size", 16)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = ConvAutoencoder(
        input_channels=3,
        frame_size=frame_size,
        latent_dim=128,
        loss_type="mse"
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("learning_rate", 0.001),
        weight_decay=cfg.get("weight_decay", 1e-5)
    )

    epochs = cfg.get("epochs", 10)
    best_val_loss = float("inf")
    patience = cfg.get("early_stopping_patience", 4)
    patience_counter = 0

    checkpoint_dir = cfg.get("checkpoint_dir", "experiments/checkpoints")
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_autoencoder.pt")
    last_checkpoint_path = os.path.join(checkpoint_dir, "last_autoencoder.pt")

    history = {"train_loss": [], "val_loss": []}

    logger.info("Starting training for %d epochs on %s...", epochs, device)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_count = 0

        for batch_tensors, _ in train_loader:
            batch_tensors = batch_tensors.to(device)
            optimizer.zero_grad()
            recon = model(batch_tensors)
            loss = model.compute_loss(batch_tensors, recon)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * batch_tensors.size(0)
            train_count += batch_tensors.size(0)

        epoch_train_loss = train_loss_total / max(1, train_count)

        # Validation phase
        model.eval()
        val_loss_total = 0.0
        val_count = 0
        val_errors: List[float] = []

        with torch.no_grad():
            for val_batch, _ in val_loader:
                val_batch = val_batch.to(device)
                recon = model(val_batch)
                loss = model.compute_loss(val_batch, recon)
                val_loss_total += loss.item() * val_batch.size(0)
                val_count += val_batch.size(0)

                errs, _ = model.get_frame_reconstruction_errors(val_batch)
                val_errors.extend(errs.cpu().tolist())

        epoch_val_loss = val_loss_total / max(1, val_count)
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)

        logger.info(
            "Epoch [%d/%d] - Train Loss: %.5f - Val Loss: %.5f",
            epoch, epochs, epoch_train_loss, epoch_val_loss
        )

        # Calibrate threshold on validation normal errors (e.g. 95th percentile)
        current_threshold = float(np.percentile(val_errors, 95.0)) if val_errors else 0.05

        # Checkpoint if best
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            save_checkpoint(
                model=model,
                checkpoint_path=best_checkpoint_path,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=epoch_val_loss,
                calibrated_threshold=current_threshold,
                extra_metadata={
                    "seed": seed,
                    "frame_size": frame_size,
                    "target_fps": target_fps,
                    "threshold_method": "percentile_95"
                }
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", epoch)
                break

    # Save last checkpoint
    save_checkpoint(
        model=model,
        checkpoint_path=last_checkpoint_path,
        optimizer=optimizer,
        epoch=epoch,
        val_loss=epoch_val_loss,
        calibrated_threshold=current_threshold
    )

    # Save training history summary
    summary_path = os.path.join("experiments", "results", "training_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "epochs_run": epoch,
            "best_val_loss": best_val_loss,
            "calibrated_threshold": current_threshold,
            "history": history
        }, f, indent=2)

    logger.info("Training complete. Best checkpoint: %s (loss: %.5f, threshold: %.5f)", best_checkpoint_path, best_val_loss, current_threshold)
    return best_checkpoint_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Video Anomaly Detection Autoencoder")
    parser.add_argument("--config", default="configs/training.yaml", help="Path to training config YAML")
    args = parser.parse_args()
    train(args.config)
