"""Sliding window sequence dataset for spatio-temporal video modeling."""
import os
from typing import List, Tuple, Dict, Any, Optional
import torch
from torch.utils.data import Dataset, DataLoader

from backend.src.engine.preprocessing.frame_extractor import FrameExtractor, ExtractedFrame
from backend.src.engine.utils.logger import get_logger

logger = get_logger("sequence_dataset")


class VideoSequenceDataset(Dataset):
    """
    Constructs temporal sliding windows of length `seq_length` across video clips.
    Output item shape: [T, 3, H, W]
    """

    def __init__(
        self,
        video_paths: List[str],
        seq_length: int = 8,
        stride: int = 2,
        target_fps: float = 5.0,
        frame_size: Tuple[int, int] = (128, 128),
    ):
        self.video_paths = [p for p in video_paths if os.path.exists(p)]
        self.seq_length = seq_length
        self.stride = stride
        self.target_fps = target_fps
        self.frame_size = frame_size
        self.extractor = FrameExtractor(target_fps=target_fps, frame_size=frame_size)

        self.sequences: List[torch.Tensor] = []
        self.sequence_metadata: List[Dict[str, Any]] = []

        self._build_sequences()

    def _build_sequences(self):
        """Extract frames per video and build overlapping temporal sequence slices."""
        for v_path in self.video_paths:
            frames = self.extractor.extract_from_file(v_path)
            if len(frames) < self.seq_length:
                continue

            tensors = torch.stack([f.tensor for f in frames], dim=0)  # [N, 3, H, W]
            timestamps = [f.timestamp_sec for f in frames]
            frame_indices = [f.frame_index for f in frames]

            n_frames = len(frames)
            for start in range(0, n_frames - self.seq_length + 1, self.stride):
                end = start + self.seq_length
                seq_tensor = tensors[start:end]  # [T, 3, H, W]

                self.sequences.append(seq_tensor)
                self.sequence_metadata.append({
                    "video_path": v_path,
                    "start_index": start,
                    "end_index": end - 1,
                    "start_timestamp_sec": timestamps[start],
                    "end_timestamp_sec": timestamps[end - 1],
                    "frame_indices": frame_indices[start:end]
                })

        logger.info(
            "Constructed %d temporal sequences (seq_len=%d, stride=%d) across %d videos",
            len(self.sequences), self.seq_length, self.stride, len(self.video_paths)
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return self.sequences[idx], self.sequence_metadata[idx]


def create_sequence_dataloader(
    video_paths: List[str],
    seq_length: int = 8,
    stride: int = 2,
    batch_size: int = 4,
    shuffle: bool = True,
    target_fps: float = 5.0,
    frame_size: Tuple[int, int] = (128, 128),
    num_workers: int = 0
) -> DataLoader:
    """Convenience factory for sequence dataloaders."""
    dataset = VideoSequenceDataset(
        video_paths=video_paths,
        seq_length=seq_length,
        stride=stride,
        target_fps=target_fps,
        frame_size=frame_size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False
    )
