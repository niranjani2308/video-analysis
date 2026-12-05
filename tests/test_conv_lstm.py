"""Unit tests for ConvLSTM cell, SpatioTemporalAutoencoder, and sequence dataset."""
import os
import torch
import pytest

from backend.src.engine.models.conv_lstm import (
    ConvLSTMCell,
    SpatioTemporalAutoencoder,
    save_conv_lstm_checkpoint,
    load_conv_lstm_checkpoint
)
from backend.src.engine.datasets.sequence_dataset import VideoSequenceDataset, create_sequence_dataloader
from backend.src.engine.inference.temporal_scorer import TemporalAnomalyScorer
from backend.src.engine.preprocessing.frame_extractor import ExtractedFrame


def test_conv_lstm_cell_forward():
    cell = ConvLSTMCell(input_channels=16, hidden_channels=32, kernel_size=3)
    x = torch.rand(2, 16, 24, 24)

    h_next, (h_state, c_state) = cell(x)
    assert h_next.shape == (2, 32, 24, 24)
    assert h_state.shape == (2, 32, 24, 24)
    assert c_state.shape == (2, 32, 24, 24)

    # Second step with previous state
    x2 = torch.rand(2, 16, 24, 24)
    h_next2, state2 = cell(x2, (h_state, c_state))
    assert h_next2.shape == (2, 32, 24, 24)


def test_spatio_temporal_autoencoder_forward_and_loss():
    model = SpatioTemporalAutoencoder(
        input_channels=3,
        frame_size=(128, 128),
        spatial_latent_channels=32,
        conv_lstm_hidden_channels=32,
        seq_length=4,
        loss_type="mse"
    )
    # [Batch=2, Seq=4, Channels=3, H=128, W=128]
    x_seq = torch.rand(2, 4, 3, 128, 128)

    recon = model(x_seq)
    assert recon.shape == (2, 4, 3, 128, 128)
    assert 0.0 <= float(recon.detach().min()) <= float(recon.detach().max()) <= 1.0

    loss = model.compute_loss(x_seq, recon)
    assert loss.item() >= 0.0
    assert torch.isfinite(loss)

    errors, _ = model.get_sequence_errors(x_seq)
    assert errors.shape == (2, 4)
    assert torch.all(errors >= 0.0)


def test_conv_lstm_checkpoint_roundtrip(temp_dir):
    model = SpatioTemporalAutoencoder(
        input_channels=3,
        frame_size=(128, 128),
        spatial_latent_channels=32,
        conv_lstm_hidden_channels=32,
        seq_length=4
    )
    ckpt_path = os.path.join(temp_dir, "conv_lstm_test.pt")
    save_conv_lstm_checkpoint(
        model=model,
        checkpoint_path=ckpt_path,
        epoch=3,
        val_loss=0.015,
        calibrated_threshold=0.025
    )

    loaded, info = load_conv_lstm_checkpoint(ckpt_path, device="cpu")
    assert info["epoch"] == 3
    assert abs(info["val_loss"] - 0.015) < 1e-5
    assert abs(info["calibrated_threshold"] - 0.025) < 1e-5
    assert loaded.seq_length == 4


def test_video_sequence_dataset(sample_normal_video):
    ds = VideoSequenceDataset(
        video_paths=[sample_normal_video],
        seq_length=4,
        stride=1,
        target_fps=5.0
    )
    assert len(ds) > 0
    seq_tensor, meta = ds[0]
    assert seq_tensor.shape == (4, 3, 128, 128)
    assert "start_timestamp_sec" in meta
    assert "end_timestamp_sec" in meta


def test_temporal_anomaly_scorer():
    model = SpatioTemporalAutoencoder(
        input_channels=3,
        frame_size=(128, 128),
        spatial_latent_channels=32,
        conv_lstm_hidden_channels=32,
        seq_length=4
    )
    scorer = TemporalAnomalyScorer(model=model, threshold=0.05, seq_length=4)

    import numpy as np
    dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)
    frames = [
        ExtractedFrame(
            frame_index=i,
            sample_index=i,
            timestamp_sec=i * 0.2,
            image_rgb=dummy_img,
            tensor=torch.rand(3, 128, 128)
        )
        for i in range(6)
    ]

    scores = scorer.score_video_frames(frames)
    assert len(scores) == 6
    for s in scores:
        assert s.score >= 0.0
        assert isinstance(s.is_anomaly, bool)


def test_temporal_anomaly_scorer_short_video_padding():
    """Verify videos shorter than seq_length still run inference cleanly without returning all zeros."""
    model = SpatioTemporalAutoencoder(
        input_channels=3,
        frame_size=(128, 128),
        spatial_latent_channels=32,
        conv_lstm_hidden_channels=32,
        seq_length=8
    )
    scorer = TemporalAnomalyScorer(model=model, threshold=0.05, seq_length=8)

    import numpy as np
    dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)
    frames = [
        ExtractedFrame(
            frame_index=i,
            sample_index=i,
            timestamp_sec=i * 0.2,
            image_rgb=dummy_img,
            tensor=torch.rand(3, 128, 128)
        )
        for i in range(3)
    ]

    scores = scorer.score_video_frames(frames)
    assert len(scores) == 3
    assert all(s.score > 0.0 for s in scores)
