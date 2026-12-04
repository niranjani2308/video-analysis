"""End-to-end preprocessing pipeline combining validation and extraction."""
import os
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch

from backend.src.engine.ingestion.video_loader import VideoLoader, VideoMetadata
from backend.src.engine.preprocessing.frame_extractor import FrameExtractor, ExtractedFrame
from backend.src.engine.utils.logger import get_logger

logger = get_logger("video_preprocessor")


class VideoPreprocessor:
    """Coordinates video ingestion validation, frame extraction, and tensor batching."""

    def __init__(
        self,
        target_fps: float = 5.0,
        frame_size: Tuple[int, int] = (128, 128),
        allowed_extensions: Optional[List[str]] = None,
        max_file_size_mb: float = 200.0,
        max_duration_seconds: float = 600.0,
    ):
        self.loader = VideoLoader(
            allowed_extensions=allowed_extensions,
            max_file_size_mb=max_file_size_mb,
            max_duration_seconds=max_duration_seconds,
        )
        self.extractor = FrameExtractor(
            target_fps=target_fps,
            frame_size=frame_size,
            normalize=True,
        )

    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None
    ) -> Tuple[VideoMetadata, List[ExtractedFrame], torch.Tensor]:
        """Validate, extract frames, and return metadata, frames list, and stacked tensor [N, 3, H, W]."""
        metadata = self.loader.validate_file(video_path)
        frames = self.extractor.extract_from_file(video_path, max_frames=max_frames)
        if not frames:
            raise RuntimeError(f"No frames extracted from video: {video_path}")

        tensor_batch = torch.stack([f.tensor for f in frames], dim=0)
        return metadata, frames, tensor_batch

    @staticmethod
    def save_evidence_frame(image_rgb: np.ndarray, output_path: str) -> str:
        """Save evidence RGB frame to disk as PNG/JPG."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, image_bgr)
        return output_path
