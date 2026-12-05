"""Unit tests for models and checkpointing."""
import torch
from backend.src.engine.models.autoencoder import ConvAutoencoder, save_checkpoint, load_checkpoint
from backend.src.engine.models.statistical_baseline import StatisticalBaseline


def test_conv_autoencoder_forward_and_loss():
    model = ConvAutoencoder(input_channels=3, frame_size=(128, 128), latent_dim=128)
    x = torch.rand(2, 3, 128, 128)

    recon = model(x)
    assert recon.shape == (2, 3, 128, 128)
    assert 0.0 <= float(recon.detach().min()) <= float(recon.detach().max()) <= 1.0

    loss = model.compute_loss(x, recon)
    assert loss.item() >= 0.0
    assert torch.isfinite(loss)

    errors, _ = model.get_frame_reconstruction_errors(x)
    assert errors.shape == (2,)
    assert torch.all(errors >= 0.0)


def test_checkpoint_roundtrip(temp_dir):
    model = ConvAutoencoder(input_channels=3, frame_size=(128, 128), latent_dim=64)
    save_path = f"{temp_dir}/ae.pt"

    save_checkpoint(
        model=model,
        checkpoint_path=save_path,
        epoch=5,
        val_loss=0.0123,
        calibrated_threshold=0.0456
    )

    loaded_model, ckpt = load_checkpoint(save_path, device="cpu")
    assert ckpt["epoch"] == 5
    assert abs(ckpt["val_loss"] - 0.0123) < 1e-5
    assert abs(ckpt["calibrated_threshold"] - 0.0456) < 1e-5
    assert loaded_model.latent_dim == 64


def test_statistical_baseline():
    baseline = StatisticalBaseline(metric="mae")
    frames = torch.rand(5, 3, 128, 128)
    scores = baseline.score_frames(frames)

    assert len(scores) == 5
    assert scores[0].item() == 0.0  # first frame baseline
    assert torch.all(scores >= 0.0)
