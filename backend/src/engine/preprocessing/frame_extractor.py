"""Frame extraction with FPS downsampling and timestamp tracking."""
from dataclasses import dataclass
from typing import List, Tuple, Generator, Optional
import cv2
import numpy as np
import torch

from backend.src.engine.utils.logger import get_logger

logger = get_logger("frame_extractor")


@dataclass
class ExtractedFrame:
    """Represents an extracted frame and its associated timing metadata."""
    frame_index: int
    sample_index: int
    timestamp_sec: float
    image_rgb: np.ndarray  # uint8 [H, W, 3] for display/evidence
    tensor: torch.Tensor   # float32 [3, H, W] normalized in [0, 1]


class FrameExtractor:
    """Extracts uniformly sampled frames from video stream while retaining exact timestamps."""

    def __init__(
        self,
        target_fps: float = 5.0,
        frame_size: Tuple[int, int] = (128, 128),  # height, width
        normalize: bool = True,
    ):
        self.target_fps = target_fps
        self.frame_size = frame_size
        self.normalize = normalize

    def extract_from_file(
        self,
        video_path: str,
        max_frames: Optional[int] = None
    ) -> List[ExtractedFrame]:
        """Extract all sampled frames from video file into memory."""
        return list(self.stream_from_file(video_path, max_frames=max_frames))

    def stream_from_file(
        self,
        video_path: str,
        max_frames: Optional[int] = None
    ) -> Generator[ExtractedFrame, None, None]:
        """Stream sampled frames lazily to maintain minimal memory overhead."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video stream: {video_path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0 or fps > 240:
                fps = 30.0

            # Compute sampling step
            step = max(1.0, fps / self.target_fps)
            next_sample_frame = 0.0
            frame_idx = 0
            sample_idx = 0

            while True:
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break

                if frame_idx >= next_sample_frame:
                    timestamp_sec = frame_idx / fps
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    # Resize to target (width, height)
                    resized_rgb = cv2.resize(
                        frame_rgb,
                        (self.frame_size[1], self.frame_size[0]),
                        interpolation=cv2.INTER_AREA
                    )

                    # Normalize to float tensor [0.0, 1.0], shape [3, H, W]
                    tensor = torch.from_numpy(resized_rgb).permute(2, 0, 1).float()
                    if self.normalize:
                        tensor = tensor / 255.0

                    yield ExtractedFrame(
                        frame_index=frame_idx,
                        sample_index=sample_idx,
                        timestamp_sec=round(timestamp_sec, 3),
                        image_rgb=resized_rgb,
                        tensor=tensor
                    )

                    sample_idx += 1
                    next_sample_frame += step
                    if max_frames and sample_idx >= max_frames:
                        break

                frame_idx += 1

        finally:
            cap.release()
            logger.debug("Extraction finished for %s (total samples: %d)", video_path, sample_idx)
