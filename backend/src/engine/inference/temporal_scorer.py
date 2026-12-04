"""Temporal anomaly scorer for video sequences using SpatioTemporalAutoencoder."""
from typing import List, Tuple, Optional
import numpy as np
import torch

from backend.src.engine.models.conv_lstm import SpatioTemporalAutoencoder
from backend.src.engine.inference.anomaly_scorer import FrameScore
from backend.src.engine.preprocessing.frame_extractor import ExtractedFrame
from backend.src.engine.utils.logger import get_logger

logger = get_logger("temporal_scorer")


class TemporalAnomalyScorer:
    """
    Computes spatio-temporal anomaly scores across sliding temporal sequences.
    For each frame, aggregates reconstruction errors across all sequence windows covering it.
    """

    def __init__(
        self,
        model: SpatioTemporalAutoencoder,
        threshold: float,
        seq_length: int = 8,
        device: str = "cpu"
    ):
        self.model = model
        self.threshold = threshold
        self.seq_length = seq_length
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def score_video_frames(
        self,
        frames: List[ExtractedFrame],
        stride: int = 1
    ) -> List[FrameScore]:
        """Compute spatio-temporal anomaly score for every extracted frame."""
        n_frames = len(frames)
        if n_frames == 0:
            return []

        # If video is shorter than seq_length, pad frames
        tensors = torch.stack([f.tensor for f in frames], dim=0)  # [N, 3, H, W]
        if n_frames < self.seq_length:
            pad_count = self.seq_length - n_frames
            tensors = torch.cat([tensors, tensors[-1:].repeat(pad_count, 1, 1, 1)], dim=0)

        frame_accum_errors = np.zeros(len(frames), dtype=np.float32)
        frame_accum_counts = np.zeros(len(frames), dtype=np.int32)

        # Slide sequence window over padded tensor length
        with torch.no_grad():
            for start in range(0, tensors.size(0) - self.seq_length + 1, stride):
                end = start + self.seq_length
                seq_batch = tensors[start:end].unsqueeze(0).to(self.device)  # [1, T, 3, H, W]

                errs, recons = self.model.get_sequence_errors(seq_batch)  # [1, T]
                errs_np = errs.cpu().squeeze(0).numpy()

                for local_idx in range(self.seq_length):
                    global_idx = start + local_idx
                    if global_idx < len(frames):
                        frame_accum_errors[global_idx] += errs_np[local_idx]
                        frame_accum_counts[global_idx] += 1

        # Calculate mean frame errors
        frame_scores: List[FrameScore] = []
        for i, frame in enumerate(frames):
            count = max(1, frame_accum_counts[i])
            mean_err = float(frame_accum_errors[i] / count)
            is_anomaly = bool(mean_err >= self.threshold)

            frame_scores.append(
                FrameScore(
                    frame_index=frame.frame_index,
                    sample_index=frame.sample_index,
                    timestamp_sec=frame.timestamp_sec,
                    score=round(mean_err, 6),
                    is_anomaly=is_anomaly,
                    reconstructed_image_rgb=None
                )
            )

        logger.info("Temporal scorer evaluated %d frames (anomalies flagged: %d, threshold: %.5f)", len(frame_scores), sum(1 for s in frame_scores if s.is_anomaly), self.threshold)
        return frame_scores
