"""Pytest test configuration and fixtures."""
import os
import shutil
import tempfile
import pytest
from fastapi.testclient import TestClient

from backend.src.api.main import app
from backend.src.api.db import init_db
from backend.src.engine.datasets.synthetic_generator import create_synthetic_video
from backend.src.engine.models.autoencoder import ConvAutoencoder, save_checkpoint
from backend.src.engine.utils.reproducibility import set_seed

# Initialize clean database tables
init_db()


@pytest.fixture(scope="session", autouse=True)
def setup_seed():
    set_seed(42)


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_normal_video(temp_dir):
    path = os.path.join(temp_dir, "normal_fixture.mp4")
    create_synthetic_video(path, duration_sec=1.5, fps=10, anomaly_window=None)
    return path


@pytest.fixture
def sample_anomalous_video(temp_dir):
    path = os.path.join(temp_dir, "anomalous_fixture.mp4")
    create_synthetic_video(
        path,
        duration_sec=2.0,
        fps=10,
        anomaly_window=(0.5, 1.5),
        anomaly_type="fast_erratic_motion"
    )
    return path


@pytest.fixture
def sample_checkpoint(temp_dir):
    model = ConvAutoencoder(input_channels=3, frame_size=(128, 128), latent_dim=128)
    ckpt_path = os.path.join(temp_dir, "test_checkpoint.pt")
    save_checkpoint(
        model=model,
        checkpoint_path=ckpt_path,
        epoch=1,
        val_loss=0.01,
        calibrated_threshold=0.015
    )
    return ckpt_path
