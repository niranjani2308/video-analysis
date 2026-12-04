"""Convolutional Autoencoder architecture for unsupervised video anomaly detection."""
import os
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.src.engine.utils.logger import get_logger

logger = get_logger("autoencoder")


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for 128x128 RGB frames.
    Downsamples from (3, 128, 128) -> (256, 8, 8) -> latent_dim -> (3, 128, 128).
    """

    def __init__(
        self,
        input_channels: int = 3,
        frame_size: Tuple[int, int] = (128, 128),
        latent_dim: int = 128,
        loss_type: str = "mse"
    ):
        super().__init__()
        self.input_channels = input_channels
        self.frame_size = frame_size
        self.latent_dim = latent_dim
        self.loss_type = loss_type.lower()

        # Encoder: 128x128 -> 64x64 -> 32x32 -> 16x16 -> 8x8
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),  # -> (32, 64, 64)
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # -> (64, 32, 32)
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # -> (128, 16, 16)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # -> (256, 8, 8)
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.flat_dim = 256 * 8 * 8
        self.fc_enc = nn.Linear(self.flat_dim, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, self.flat_dim)

        # Decoder: 8x8 -> 16x16 -> 32x32 -> 64x64 -> 128x128
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # -> (128, 16, 16)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # -> (64, 32, 32)
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # -> (32, 64, 64)
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(32, input_channels, kernel_size=4, stride=2, padding=1),  # -> (3, 128, 128)
            nn.Sigmoid(),  # Bound output to [0, 1] matching normalized RGB inputs
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        flat = feat.view(feat.size(0), -1)
        latent = self.fc_enc(flat)
        return latent

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        flat = self.fc_dec(latent)
        feat = flat.view(flat.size(0), 256, 8, 8)
        recon = self.decoder(feat)
        return recon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encode(x)
        recon = self.decode(latent)
        return recon

    def compute_loss(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Compute training scalar loss."""
        if self.loss_type == "mae":
            return F.l1_loss(recon, x)
        return F.mse_loss(recon, x)

    def get_frame_reconstruction_errors(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-frame reconstruction errors and reconstructed frames.
        Returns:
            errors: 1D Tensor of shape [B] with mean error per frame.
            reconstructed: Tensor of shape [B, 3, H, W]
        """
        self.eval()
        with torch.no_grad():
            recon = self.forward(x)
            if self.loss_type == "mae":
                diff = torch.abs(x - recon)
            else:
                diff = (x - recon) ** 2
            # Mean error across channels and spatial dimensions (C, H, W)
            frame_errors = diff.mean(dim=(1, 2, 3))
        return frame_errors, recon


def save_checkpoint(
    model: ConvAutoencoder,
    checkpoint_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    val_loss: float = 0.0,
    calibrated_threshold: float = 0.0,
    extra_metadata: Optional[Dict[str, Any]] = None
) -> str:
    """Save model weights and metadata into a reproducible checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_channels": model.input_channels,
            "frame_size": model.frame_size,
            "latent_dim": model.latent_dim,
            "loss_type": model.loss_type,
        },
        "epoch": epoch,
        "val_loss": float(val_loss),
        "calibrated_threshold": float(calibrated_threshold),
        "metadata": extra_metadata or {}
    }
    if optimizer:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, checkpoint_path)
    logger.info("Saved model checkpoint to %s (val_loss=%.5f)", checkpoint_path, val_loss)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    device: str = "cpu"
) -> Tuple[ConvAutoencoder, Dict[str, Any]]:
    """Load model and metadata from disk."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("model_config", {})
    model = ConvAutoencoder(
        input_channels=cfg.get("input_channels", 3),
        frame_size=cfg.get("frame_size", (128, 128)),
        latent_dim=cfg.get("latent_dim", 128),
        loss_type=cfg.get("loss_type", "mse")
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info("Loaded model from %s (epoch %s, val_loss: %s)", checkpoint_path, checkpoint.get("epoch"), checkpoint.get("val_loss"))
    return model, checkpoint
