"""Video file ingestion, format validation, and decoding verification."""
import os
from dataclasses import dataclass, asdict
from typing import List, Optional
import cv2

from backend.src.engine.utils.logger import get_logger

logger = get_logger("video_loader")


class IngestionError(Exception):
    """Base exception for video ingestion errors."""
    pass


class InvalidExtensionError(IngestionError):
    """Raised when video file format is unsupported."""
    pass


class FileTooLargeError(IngestionError):
    """Raised when video file size exceeds allowed threshold."""
    pass


class DurationExceededError(IngestionError):
    """Raised when video duration exceeds allowed limit."""
    pass


class CorruptVideoError(IngestionError):
    """Raised when video file is empty, unreadable, or fail decoding."""
    pass


@dataclass
class VideoMetadata:
    """Metadata container for ingested video files."""
    file_path: str
    file_name: str
    file_size_bytes: int
    extension: str
    frame_count: int
    fps: float
    duration_sec: float
    width: int
    height: int
    is_valid: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class VideoLoader:
    """Validates and loads video streams from disk."""

    def __init__(
        self,
        allowed_extensions: Optional[List[str]] = None,
        max_file_size_mb: float = 200.0,
        max_duration_seconds: float = 600.0,
    ):
        self.allowed_extensions = [
            ext.lower() for ext in (allowed_extensions or [".mp4", ".avi", ".mov"])
        ]
        self.max_file_size_mb = max_file_size_mb
        self.max_duration_seconds = max_duration_seconds

    def validate_file(self, file_path: str) -> VideoMetadata:
        """Validate file existence, size, extension, metadata, and test decode first frames."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Video file not found at: {file_path}")

        file_size_bytes = os.path.getsize(file_path)
        if file_size_bytes == 0:
            raise CorruptVideoError(f"Video file is empty (0 bytes): {file_path}")

        file_size_mb = file_size_bytes / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            raise FileTooLargeError(
                f"File size {file_size_mb:.2f}MB exceeds limit of {self.max_file_size_mb}MB"
            )

        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        if ext not in self.allowed_extensions:
            raise InvalidExtensionError(
                f"Extension '{ext}' not allowed. Supported formats: {self.allowed_extensions}"
            )

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise CorruptVideoError(f"OpenCV failed to open video stream: {file_path}")

        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Guard against invalid FPS/frame_count reported by headers
            if fps <= 0 or fps > 240:
                fps = 30.0  # Fallback estimate

            duration_sec = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

            if self.max_duration_seconds > 0 and duration_sec > self.max_duration_seconds:
                raise DurationExceededError(
                    f"Video duration ({duration_sec:.2f}s) exceeds limit of {self.max_duration_seconds}s"
                )

            # Test decode the first frame
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                raise CorruptVideoError(f"Failed to decode initial frame from video: {file_path}")

            # If frame count was reported as 0 or negative, count frames
            if frame_count <= 0:
                counted = 1
                while True:
                    ret, _ = cap.read()
                    if not ret:
                        break
                    counted += 1
                frame_count = counted
                duration_sec = frame_count / fps

            metadata = VideoMetadata(
                file_path=os.path.abspath(file_path),
                file_name=os.path.basename(file_path),
                file_size_bytes=file_size_bytes,
                extension=ext,
                frame_count=frame_count,
                fps=round(fps, 3),
                duration_sec=round(duration_sec, 3),
                width=width if width > 0 else frame.shape[1],
                height=height if height > 0 else frame.shape[0],
                is_valid=True
            )
            logger.info("Successfully validated %s (duration: %.2fs, frames: %d)", metadata.file_name, metadata.duration_sec, metadata.frame_count)
            return metadata

        finally:
            cap.release()
