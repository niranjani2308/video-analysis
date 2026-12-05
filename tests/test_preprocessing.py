"""Unit tests for frame extraction and preprocessing."""
import torch
import numpy as np
from backend.src.engine.preprocessing.frame_extractor import FrameExtractor
from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor


def test_frame_extractor_sampling(sample_normal_video):
    target_fps = 5.0
    extractor = FrameExtractor(target_fps=target_fps, frame_size=(128, 128))
    frames = extractor.extract_from_file(sample_normal_video)

    assert len(frames) > 0
    first = frames[0]
    assert first.tensor.shape == (3, 128, 128)
    assert first.tensor.dtype == torch.float32
    assert 0.0 <= float(first.tensor.min()) <= float(first.tensor.max()) <= 1.0

    # Ensure timestamps monotonically increase
    timestamps = [f.timestamp_sec for f in frames]
    assert timestamps == sorted(timestamps)


def test_video_preprocessor_pipeline(sample_normal_video):
    preprocessor = VideoPreprocessor(target_fps=5.0, frame_size=(128, 128))
    metadata, frames, tensor_batch = preprocessor.process_video(sample_normal_video)

    assert metadata.is_valid is True
    assert len(frames) == tensor_batch.shape[0]
    assert tensor_batch.shape[1:] == (3, 128, 128)
