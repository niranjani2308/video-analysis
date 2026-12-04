"""Training pipeline for Spatio-Temporal ConvLSTM Autoencoder."""
import os
import argparse
import json
import yaml
from typing import List
import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.src.engine.utils.logger import get_logger
from backend.src.engine.utils.reproducibility import set_seed
from backend.src.engine.datasets.dataset_split import VideoSplitter
from backend.src.engine.datasets.sequence_dataset import VideoSequenceDataset
from backend.src.engine.models.conv_lstm import SpatioTemporalAutoencoder, save_conv_lstm_checkpoint
from backend.src.engine.training.train import resolve_training_videos


def train_conv_lstm(
    epochs: int = 10,
    seq_length: int = 8,
    stride: int = 4,
    batch_size: int = 8,
    lr: float = 0.001,
    device_str: str = "cpu",
    seed: int = 42
):
    logger = get_logger("train_conv_lstm", log_file="experiments/logs/train_conv_lstm.log")
    set_seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")

    dataset_cfg_path = "configs/dataset.yaml"
    if os.path.exists(dataset_cfg_path):
        with open(dataset_cfg_path, "r", encoding="utf-8") as f:
            dataset_cfg = yaml.safe_load(f)["dataset"]
    else:
        dataset_cfg = {"data_dirs": {"raw": "data/raw"}, "target_fps": 5, "frame_size": [128, 128]}

    video_paths, dataset_source, _ = resolve_training_videos(dataset_cfg)
    frame_size = tuple(dataset_cfg.get("frame_size", [128, 128]))
    target_fps = float(dataset_cfg.get("target_fps", 5.0))

    splitter = VideoSplitter(val_ratio=0.2, test_ratio=0.0, seed=seed)
    splits = splitter.split_videos(video_paths)
    train_videos = [item["path"] for item in splits["splits"]["train"]]
    val_videos = [item["path"] for item in splits["splits"]["val"]]

    logger.info(
        "ConvLSTM training (%s) on %d train videos, %d val videos (seq_len=%d, stride=%d)",
        dataset_source, len(train_videos), len(val_videos), seq_length, stride
    )

    train_ds = VideoSequenceDataset(train_videos, seq_length=seq_length, stride=stride, target_fps=target_fps, frame_size=frame_size)
    val_ds = VideoSequenceDataset(val_videos, seq_length=seq_length, stride=stride, target_fps=target_fps, frame_size=frame_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SpatioTemporalAutoencoder(
        input_channels=3,
        frame_size=frame_size,
        spatial_latent_channels=64,
        conv_lstm_hidden_channels=64,
        seq_length=seq_length,
        loss_type="mse"
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    best_val_loss = float("inf")
    best_threshold = 0.02
    checkpoint_path = "experiments/checkpoints/best_conv_lstm.pt"
    history = {"train_loss": [], "val_loss": []}

    logger.info("Starting ConvLSTM training for %d epochs on %s...", epochs, device)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0

        for batch_seq, _ in train_loader:
            batch_seq = batch_seq.to(device)
            optimizer.zero_grad()
            recon = model(batch_seq)
            loss = model.compute_loss(batch_seq, recon)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_seq.size(0)
            train_count += batch_seq.size(0)

        epoch_train_loss = train_loss / max(1, train_count)

        model.eval()
        val_loss = 0.0
        val_count = 0
        val_errors: List[float] = []

        with torch.no_grad():
            for val_seq, _ in val_loader:
                val_seq = val_seq.to(device)
                recon = model(val_seq)
                loss = model.compute_loss(val_seq, recon)
                val_loss += loss.item() * val_seq.size(0)
                val_count += val_seq.size(0)

                errs, _ = model.get_sequence_errors(val_seq)
                val_errors.extend(errs.cpu().view(-1).tolist())

        epoch_val_loss = val_loss / max(1, val_count)
        current_threshold = float(np.percentile(val_errors, 95.0)) if val_errors else 0.02
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)

        logger.info(
            "Epoch [%d/%d] - Train Loss: %.5f - Val Loss: %.5f - Threshold: %.5f",
            epoch, epochs, epoch_train_loss, epoch_val_loss, current_threshold
        )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_threshold = current_threshold
            save_conv_lstm_checkpoint(
                model=model,
                checkpoint_path=checkpoint_path,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=epoch_val_loss,
                calibrated_threshold=current_threshold,
                extra_metadata={
                    "seed": seed,
                    "dataset_source": dataset_source,
                    "frame_size": frame_size,
                    "target_fps": target_fps
                }
            )

    summary_path = os.path.join("experiments", "results", "conv_lstm_training_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_source": dataset_source,
            "train_videos": len(train_videos),
            "val_videos": len(val_videos),
            "train_sequences": len(train_ds),
            "val_sequences": len(val_ds),
            "epochs_run": epochs,
            "best_val_loss": best_val_loss,
            "calibrated_threshold": best_threshold,
            "history": history
        }, f, indent=2)

    logger.info("ConvLSTM training completed (%s). Best checkpoint: %s (val_loss=%.5f)", dataset_source, checkpoint_path, best_val_loss)
    return checkpoint_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SpatioTemporal ConvLSTM Autoencoder")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--seq_length", type=int, default=8, help="Temporal sequence length")
    parser.add_argument("--stride", type=int, default=4, help="Sequence window stride")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    args = parser.parse_args()
    train_conv_lstm(epochs=args.epochs, seq_length=args.seq_length, stride=args.stride, batch_size=args.batch_size)
