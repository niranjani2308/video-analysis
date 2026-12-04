"""PyTorch Dataset and DataLoader abstractions for video frame processing."""
from typing import List, Tuple, Dict, Any, Optional
import os
import torch
from torch.utils.data import Dataset, DataLoader

from backend.src.engine.preprocessing.frame_extractor import FrameExtractor, ExtractedFrame
from backend.src.engine.utils.logger import get_logger

logger = get_logger("dataset_loader")


class VideoFrameDataset(Dataset):
    """PyTorch Dataset that extracts and supplies normalized video frames."""

    def __init__(
        self,
        video_paths: List[str],
        target_fps: float = 5.0,
        frame_size: Tuple[int, int] = (128, 128),
        preload_into_memory: bool = True
    ):
        self.video_paths = [p for p in video_paths if os.path.exists(p)]
        self.target_fps = target_fps
        self.frame_size = frame_size
        self.preload_into_memory = preload_into_memory
        self.extractor = FrameExtractor(target_fps=target_fps, frame_size=frame_size)

        self.frames: List[ExtractedFrame] = []
        self.frame_sources: List[str] = []

        if preload_into_memory:
            self._load_all_frames()

    def _load_all_frames(self):
        """Extract all sampled frames from target video paths."""
        for v_path in self.video_paths:
            extracted = self.extractor.extract_from_file(v_path)
            for f in extracted:
                self.frames.append(f)
                self.frame_sources.append(v_path)
        logger.info("Loaded %d frames across %d videos into dataset", len(self.frames), len(self.video_paths))

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        frame_obj = self.frames[idx]
        metadata = {
            "source_video": self.frame_sources[idx],
            "frame_index": frame_obj.frame_index,
            "sample_index": frame_obj.sample_index,
            "timestamp_sec": frame_obj.timestamp_sec,
        }
        return frame_obj.tensor, metadata


def create_dataloader(
    video_paths: List[str],
    batch_size: int = 16,
    shuffle: bool = True,
    target_fps: float = 5.0,
    frame_size: Tuple[int, int] = (128, 128),
    num_workers: int = 0
) -> DataLoader:
    """Convenience factory to create a DataLoader for video frames."""
    dataset = VideoFrameDataset(
        video_paths=video_paths,
        target_fps=target_fps,
        frame_size=frame_size,
        preload_into_memory=True
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False
    )
