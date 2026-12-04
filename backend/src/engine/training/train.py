"""Training script for video anomaly detection Autoencoder."""
import os
import argparse
import json
import glob
from typing import Dict, Any, List, Tuple
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.src.engine.utils.logger import get_logger
from backend.src.engine.utils.reproducibility import set_seed
from backend.src.engine.datasets.synthetic_generator import create_synthetic_video
from backend.src.engine.datasets.dataset_split import VideoSplitter
from backend.src.engine.datasets.dataset_loader import VideoFrameDataset
from backend.src.engine.models.autoencoder import ConvAutoencoder, save_checkpoint


def resolve_training_videos(dataset_cfg: Dict[str, Any]) -> Tuple[List[str], str, float]:
    """
    Prefer real UCSDped2 normal training clips if present; otherwise fall back to synthetic clips.
    Returns (video_paths, dataset_source, test_split_ratio).
    """
    data_dirs = dataset_cfg.get("data_dirs", {})
    ucsd_train_dir = data_dirs.get("ucsd_train", "data/raw/ucsd_ped2/train")
    if os.path.isdir(ucsd_train_dir):
        ucsd_videos = sorted(
            glob.glob(os.path.join(ucsd_train_dir, "*.mp4"))
            + glob.glob(os.path.join(ucsd_train_dir, "*.avi"))
        )
        if ucsd_videos:
            # Official UCSDped2 already provides a separate held-out test folder
            return ucsd_videos, "ucsd_ped2", 0.0

    raw_dir = data_dirs.get("raw", "data/raw")
    os.makedirs(raw_dir, exist_ok=True)
    existing = sorted(
        glob.glob(os.path.join(raw_dir, "normal_*.mp4"))
        + glob.glob(os.path.join(raw_dir, "normal_*.avi"))
    )
    if len(existing) >= 6:
        return existing, "synthetic", 0.2

    created = []
    for i in range(1, 7):
        path = os.path.join(raw_dir, f"normal_clip_{i:02d}.mp4")
        if not os.path.exists(path):
            create_synthetic_video(path, duration_sec=3.0, fps=15)
        created.append(path)
    return created, "synthetic", 0.2


def train(config_path: str = "configs/training.yaml"):
    """Execute complete training pipeline according to configuration."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Training config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["training"]

    log_dir = cfg.get("log_dir", "experiments/logs")
    logger = get_logger("train", log_file=os.path.join(log_dir, "train.log"))

    seed = cfg.get("seed", 42)
    set_seed(seed)

    device_str = cfg.get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Load dataset & model configs
    dataset_cfg_path = "configs/dataset.yaml"
    if os.path.exists(dataset_cfg_path):
        with open(dataset_cfg_path, "r", encoding="utf-8") as f:
            dataset_cfg = yaml.safe_load(f)["dataset"]
    else:
        dataset_cfg = {"data_dirs": {"raw": "data/raw", "splits": "data/splits"}, "target_fps": 5, "frame_size": [128, 128]}

    model_cfg_path = "configs/model.yaml"
    if os.path.exists(model_cfg_path):
        with open(model_cfg_path, "r", encoding="utf-8") as f:
            full_model_cfg = yaml.safe_load(f)
            model_cfg = full_model_cfg.get("model", {})
            scoring_cfg = full_model_cfg.get("scoring", {})
    else:
        model_cfg = {}
        scoring_cfg = {}

    manifest_sha256 = None
    if manifest_path := cfg.get("split_manifest"):
        from backend.src.engine.evaluation.evaluator import fingerprint

        with open(manifest_path, encoding="utf-8") as file:
            split_manifest = json.load(file)
        manifest_sha256 = fingerprint(manifest_path)
        dataset_source = split_manifest["dataset"]
        seen = set()
        for split in ("train", "val", "official_test"):
            if not split_manifest["splits"][split]:
                raise ValueError(f"Empty split: {split}")
            for item in split_manifest["splits"][split]:
                digest = fingerprint(item["path"])
                if digest != item["sha256"] or digest in seen:
                    raise ValueError(f"Changed or duplicate clip: {item['path']}")
                seen.add(digest)
    else:
        splits_dir = dataset_cfg["data_dirs"].get("splits", "data/splits")
        video_paths, dataset_source, default_test_ratio = resolve_training_videos(dataset_cfg)
        test_ratio = default_test_ratio if dataset_source == "ucsd_ped2" else cfg.get("test_split_ratio", 0.2)

        logger.info("Using dataset source '%s' (%d normal clips)", dataset_source, len(video_paths))

        splitter = VideoSplitter(
            val_ratio=cfg.get("val_split_ratio", 0.2),
            test_ratio=test_ratio,
            seed=seed
        )
        manifest_path = os.path.join(splits_dir, "manifest.json")
        split_manifest = splitter.split_videos(video_paths, output_manifest_path=manifest_path)

    train_videos = [item["path"] for item in split_manifest["splits"]["train"]]
    val_videos = [item["path"] for item in split_manifest["splits"]["val"]]
    logger.info("Video splits: Train=%d videos, Val=%d videos", len(train_videos), len(val_videos))

    frame_size = tuple(dataset_cfg.get("frame_size", [128, 128]))
    target_fps = float(dataset_cfg.get("target_fps", 5.0))

    train_dataset = VideoFrameDataset(train_videos, target_fps=target_fps, frame_size=frame_size)
    val_dataset = VideoFrameDataset(val_videos, target_fps=target_fps, frame_size=frame_size)

    batch_size = cfg.get("batch_size", 16)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    latent_dim = int(model_cfg.get("latent_dim", 128))
    loss_type = str(model_cfg.get("loss_type", "mse"))
    percentile_val = float(scoring_cfg.get("percentile_value", 95.0))
    threshold_method = str(scoring_cfg.get("threshold_method", "percentile"))
    z_mult = float(scoring_cfg.get("z_score_multiplier", 2.5))

    model = ConvAutoencoder(
        input_channels=int(model_cfg.get("input_channels", 3)),
        frame_size=frame_size,
        latent_dim=latent_dim,
        loss_type=loss_type
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("learning_rate", 0.001),
        weight_decay=cfg.get("weight_decay", 1e-5)
    )

    epochs = cfg.get("epochs", 15)
    best_val_loss = float("inf")
    patience = cfg.get("early_stopping_patience", 4)
    patience_counter = 0

    checkpoint_dir = cfg.get("checkpoint_dir", "experiments/checkpoints")
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_autoencoder.pt")
    last_checkpoint_path = os.path.join(checkpoint_dir, "last_autoencoder.pt")

    history = {"train_loss": [], "val_loss": []}
    best_threshold = 0.05
    current_threshold = 0.05

    logger.info("Starting ConvAutoencoder training for %d epochs on %s...", epochs, device)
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

        if val_errors:
            if threshold_method == "z_score":
                current_threshold = float(np.mean(val_errors) + z_mult * np.std(val_errors))
            else:
                current_threshold = float(np.percentile(val_errors, percentile_val))
        else:
            current_threshold = 0.05

        logger.info(
            "Epoch [%d/%d] - Train Loss: %.5f - Val Loss: %.5f - Threshold: %.5f",
            epoch, epochs, epoch_train_loss, epoch_val_loss, current_threshold
        )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_threshold = current_threshold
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
                    "split_manifest": manifest_path,
                    "split_sha256": manifest_sha256,
                    "dataset_source": dataset_source,
                    "frame_size": frame_size,
                    "target_fps": target_fps,
                    "threshold_method": f"{threshold_method}_{percentile_val}" if threshold_method == "percentile" else f"z_score_{z_mult}"
                }
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", epoch)
                break

    save_checkpoint(
        model=model,
        checkpoint_path=last_checkpoint_path,
        optimizer=optimizer,
        epoch=epoch,
        val_loss=epoch_val_loss,
        calibrated_threshold=current_threshold,
        extra_metadata={"dataset_source": dataset_source}
    )

    summary_path = cfg.get("summary_path", "experiments/results/training_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_source": dataset_source,
            "split_manifest": manifest_path,
            "split_sha256": manifest_sha256,
            "train_videos": len(train_videos),
            "val_videos": len(val_videos),
            "train_frames": len(train_dataset),
            "val_frames": len(val_dataset),
            "epochs_run": epoch,
            "best_val_loss": best_val_loss,
            "calibrated_threshold": best_threshold,
            "history": history
        }, f, indent=2)

    logger.info(
        "Training complete (%s). Best checkpoint: %s (loss: %.5f, threshold: %.5f)",
        dataset_source, best_checkpoint_path, best_val_loss, best_threshold
    )
    return best_checkpoint_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Video Anomaly Detection Autoencoder")
    parser.add_argument("--config", default="configs/training.yaml", help="Path to training config YAML")
    args = parser.parse_args()
    train(args.config)
