"""Unit tests for video ingestion and validation."""
import os
import pytest
from backend.src.engine.ingestion.video_loader import (
    VideoLoader,
    VideoMetadata,
    InvalidExtensionError,
    FileTooLargeError,
    CorruptVideoError
)


def test_valid_video_ingestion(sample_normal_video):
    loader = VideoLoader(allowed_extensions=[".mp4", ".avi"])
    meta = loader.validate_file(sample_normal_video)

    assert isinstance(meta, VideoMetadata)
    assert meta.is_valid is True
    assert meta.frame_count > 0
    assert meta.fps > 0
    assert meta.duration_sec > 0
    assert meta.width == 128
    assert meta.height == 128


def test_missing_video_raises_file_not_found(temp_dir):
    loader = VideoLoader()
    with pytest.raises(FileNotFoundError):
        loader.validate_file(os.path.join(temp_dir, "non_existent.mp4"))


def test_empty_video_raises_corrupt_error(temp_dir):
    empty_file = os.path.join(temp_dir, "empty.mp4")
    with open(empty_file, "wb") as f:
        pass  # 0 bytes

    loader = VideoLoader()
    with pytest.raises(CorruptVideoError):
        loader.validate_file(empty_file)


def test_invalid_extension_raises_error(temp_dir):
    invalid_file = os.path.join(temp_dir, "test.txt")
    with open(invalid_file, "w") as f:
        f.write("not a video")

    loader = VideoLoader(allowed_extensions=[".mp4", ".avi"])
    with pytest.raises(InvalidExtensionError):
        loader.validate_file(invalid_file)


def test_file_too_large_raises_error(sample_normal_video):
    # Set max file size to tiny 0.0001 MB
    loader = VideoLoader(max_file_size_mb=0.0001)
    with pytest.raises(FileTooLargeError):
        loader.validate_file(sample_normal_video)
