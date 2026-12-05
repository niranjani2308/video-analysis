"""Unit tests for dataset split disjointness and dataloading."""
import os
import pytest
from backend.src.engine.datasets.dataset_split import VideoSplitter
from backend.src.engine.datasets.dataset_loader import VideoFrameDataset, create_dataloader
from backend.src.engine.datasets.synthetic_generator import create_synthetic_video


def test_video_splitter_disjointness(temp_dir):
    # Create 5 video fixtures
    v_paths = []
    for i in range(5):
        p = os.path.join(temp_dir, f"video_{i}.mp4")
        create_synthetic_video(p, duration_sec=1.0, fps=10)
        v_paths.append(p)

    splitter = VideoSplitter(val_ratio=0.2, test_ratio=0.2, seed=42)
    manifest = splitter.split_videos(v_paths)

    train_names = {x["name"] for x in manifest["splits"]["train"]}
    val_names = {x["name"] for x in manifest["splits"]["val"]}
    test_names = {x["name"] for x in manifest["splits"]["test"]}

    assert len(train_names) > 0
    assert len(val_names) > 0
    assert len(test_names) > 0

    # Verify zero leakage / mutually exclusive splits
    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(test_names)
    assert val_names.isdisjoint(test_names)


def test_video_frame_dataset_and_loader(sample_normal_video):
    dataset = VideoFrameDataset([sample_normal_video], target_fps=5.0, frame_size=(128, 128))
    assert len(dataset) > 0

    tensor, meta = dataset[0]
    assert tensor.shape == (3, 128, 128)
    assert "timestamp_sec" in meta
    assert "source_video" in meta

    loader = create_dataloader([sample_normal_video], batch_size=4, target_fps=5.0)
    batch_tensor, _ = next(iter(loader))
    assert batch_tensor.shape[0] <= 4
    assert batch_tensor.shape[1:] == (3, 128, 128)
