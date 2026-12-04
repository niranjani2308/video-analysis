"""Spatio-Temporal ConvLSTM Autoencoder for video sequence anomaly detection.

Processes sequences of frames [B, T, C, H, W] to model appearance and temporal motion dynamics.
"""

from typing import Tuple, List, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.src.engine.utils.logger import get_logger

logger = get_logger("conv_lstm")


class ConvLSTMCell(nn.Module):
    """
    2D Convolutional LSTM Cell that maintains spatial dimensions while propagating temporal state.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        padding: int = 1
    ):
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.padding = padding

        # Combined convolution for all 4 gates (input, forget, cell candidate, output)
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        x: [B, C_in, H, W]
        state: tuple of (h, c), each [B, C_hidden, H, W]
        """
        batch_size, _, height, width = x.shape

        if state is None:
            h = torch.zeros(batch_size, self.hidden_channels, height, width, device=x.device, dtype=x.dtype)
            c = torch.zeros(batch_size, self.hidden_channels, height, width, device=x.device, dtype=x.dtype)
        else:
            h, c = state

        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, g, o = torch.split(gates, self.hidden_channels, dim=1)

        input_gate = torch.sigmoid(i)
        forget_gate = torch.sigmoid(f)
        candidate = torch.tanh(g)
        output_gate = torch.sigmoid(o)

        c_next = forget_gate * c + input_gate * candidate
        h_next = output_gate * torch.tanh(c_next)

        return h_next, (h_next, c_next)


class SpatioTemporalAutoencoder(nn.Module):
    """
    Spatio-Temporal Video Autoencoder combining 2D CNN spatial compression and ConvLSTM temporal modeling.
    Input: [B, T, 3, 128, 128]
    Output: Reconstructed sequence [B, T, 3, 128, 128]
    """

    def __init__(
        self,
        input_channels: int = 3,
        frame_size: Tuple[int, int] = (128, 128),
        spatial_latent_channels: int = 64,
        conv_lstm_hidden_channels: int = 64,
        seq_length: int = 8,
        loss_type: str = "mse"
    ):
        super().__init__()
        self.input_channels = input_channels
        self.frame_size = frame_size
        self.spatial_latent_channels = spatial_latent_channels
        self.conv_lstm_hidden_channels = conv_lstm_hidden_channels
        self.seq_length = seq_length
        self.loss_type = loss_type.lower()

        # Spatial Encoder: (3, 128, 128) -> (32, 64, 64) -> (64, 32, 32)
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, spatial_latent_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(spatial_latent_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Temporal Recurrent Core: 2 ConvLSTM layers operating at (32, 32) spatial feature resolution
        self.conv_lstm_1 = ConvLSTMCell(
            input_channels=spatial_latent_channels,
            hidden_channels=conv_lstm_hidden_channels,
            kernel_size=3,
            padding=1
        )
        self.conv_lstm_2 = ConvLSTMCell(
            input_channels=conv_lstm_hidden_channels,
            hidden_channels=conv_lstm_hidden_channels,
            kernel_size=3,
            padding=1
        )

        # Spatial Decoder: (64, 32, 32) -> (32, 64, 64) -> (3, 128, 128)
        self.spatial_decoder = nn.Sequential(
            nn.ConvTranspose2d(conv_lstm_hidden_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.ConvTranspose2d(32, input_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Bound output to [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, C, H, W]
        Returns: [B, T, C, H, W] reconstructed sequence
        """
        batch_size, seq_len, channels, height, width = x.shape

        # Step 1: Spatial compression per frame across time
        # Flatten batch and time dimensions for spatial encoder: (B * T, C, H, W)
        x_reshaped = x.view(batch_size * seq_len, channels, height, width)
        spatial_feats = self.spatial_encoder(x_reshaped)  # (B*T, 64, 32, 32)
        _, feat_c, feat_h, feat_w = spatial_feats.shape
        spatial_feats = spatial_feats.view(batch_size, seq_len, feat_c, feat_h, feat_w)

        # Step 2: Temporal ConvLSTM propagation
        state_1 = None
        state_2 = None
        temporal_outputs = []

        for t in range(seq_len):
            xt = spatial_feats[:, t]
            h1, state_1 = self.conv_lstm_1(xt, state_1)
            h2, state_2 = self.conv_lstm_2(h1, state_2)
            temporal_outputs.append(h2)

        temporal_stacked = torch.stack(temporal_outputs, dim=1)  # (B, T, 64, 32, 32)

        # Step 3: Spatial expansion back to RGB frames
        temporal_flat = temporal_stacked.view(batch_size * seq_len, feat_c, feat_h, feat_w)
        recon_flat = self.spatial_decoder(temporal_flat)  # (B*T, 3, 128, 128)
        recon = recon_flat.view(batch_size, seq_len, channels, height, width)

        return recon

    def compute_loss(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Compute sequence reconstruction loss."""
        if self.loss_type == "mae":
            return F.l1_loss(recon, x)
        return F.mse_loss(recon, x)

    def get_sequence_errors(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-frame reconstruction errors for sequence batch.
        Returns:
            errors: [B, T] tensor of frame-level reconstruction errors.
            reconstructed: [B, T, C, H, W] tensor.
        """
        self.eval()
        with torch.no_grad():
            recon = self.forward(x)
            if self.loss_type == "mae":
                diff = torch.abs(x - recon)
            else:
                diff = (x - recon) ** 2
            # Mean error across spatial and channel dims (dim 2, 3, 4) -> [B, T]
            frame_errors = diff.mean(dim=(2, 3, 4))
        return frame_errors, recon


def save_conv_lstm_checkpoint(
    model: SpatioTemporalAutoencoder,
    checkpoint_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    val_loss: float = 0.0,
    calibrated_threshold: float = 0.0,
    extra_metadata: Optional[Dict[str, Any]] = None
) -> str:
    """Save SpatioTemporalAutoencoder weights and metadata."""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    payload = {
        "model_type": "SpatioTemporalAutoencoder",
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_channels": model.input_channels,
            "frame_size": model.frame_size,
            "spatial_latent_channels": model.spatial_latent_channels,
            "conv_lstm_hidden_channels": model.conv_lstm_hidden_channels,
            "seq_length": model.seq_length,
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
    logger.info("Saved ConvLSTM checkpoint to %s (val_loss=%.5f)", checkpoint_path, val_loss)
    return checkpoint_path


def load_conv_lstm_checkpoint(
    checkpoint_path: str,
    device: str = "cpu"
) -> Tuple[SpatioTemporalAutoencoder, Dict[str, Any]]:
    """Load SpatioTemporalAutoencoder from disk."""
    import os
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("model_config", {})
    model = SpatioTemporalAutoencoder(
        input_channels=cfg.get("input_channels", 3),
        frame_size=cfg.get("frame_size", (128, 128)),
        spatial_latent_channels=cfg.get("spatial_latent_channels", 64),
        conv_lstm_hidden_channels=cfg.get("conv_lstm_hidden_channels", 64),
        seq_length=cfg.get("seq_length", 8),
        loss_type=cfg.get("loss_type", "mse")
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info("Loaded ConvLSTM model from %s (epoch %s, val_loss: %s)", checkpoint_path, checkpoint.get("epoch"), checkpoint.get("val_loss"))
    return model, checkpoint
