"""Simple statistical baseline comparing temporal frame differences."""
from typing import List, Tuple, Optional
import numpy as np
import torch

from backend.src.engine.utils.logger import get_logger

logger = get_logger("statistical_baseline")


class StatisticalBaseline:
    """
    Baseline anomaly scorer based on frame-to-frame change statistic:
    score_t = mean(|frame_t - frame_{t-1}|).
    """

    def __init__(self, metric: str = "mae"):
        self.metric = metric.lower()
        self.calibrated_threshold: float = 0.05

    def score_frames(self, frames_tensor: torch.Tensor) -> torch.Tensor:
        """
        Compute frame change score timeline for a sequence of frames [N, 3, H, W].
        Returns 1D tensor [N] of anomaly scores. First frame score defaults to 0.
        """
        n_frames = frames_tensor.shape[0]
        if n_frames == 0:
            return torch.empty(0)
        if n_frames == 1:
            return torch.zeros(1)

        diffs = frames_tensor[1:] - frames_tensor[:-1]
        if self.metric == "mse":
            frame_scores = (diffs ** 2).mean(dim=(1, 2, 3))
        else:
            frame_scores = torch.abs(diffs).mean(dim=(1, 2, 3))

        # Pad first frame with 0.0
        scores = torch.cat([torch.tensor([0.0], dtype=frame_scores.dtype), frame_scores])
        return scores

    def calibrate(self, normal_tensors: List[torch.Tensor], percentile: float = 95.0) -> float:
        """Calibrate anomaly threshold on normal validation video clips."""
        all_scores = []
        for tensor in normal_tensors:
            scores = self.score_frames(tensor)
            all_scores.extend(scores.tolist())

        if not all_scores:
            self.calibrated_threshold = 0.05
        else:
            self.calibrated_threshold = float(np.percentile(all_scores, percentile))

        logger.info("Calibrated statistical baseline threshold: %.5f (percentile: %.1f)", self.calibrated_threshold, percentile)
        return self.calibrated_threshold
