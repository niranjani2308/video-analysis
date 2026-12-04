"""Frame-level anomaly scoring with model inference and thresholding."""
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import torch

from backend.src.engine.models.autoencoder import ConvAutoencoder
from backend.src.engine.utils.logger import get_logger

logger = get_logger("anomaly_scorer")


@dataclass
class FrameScore:
    """Anomaly score container for a single sampled frame."""
    frame_index: int
    sample_index: int
    timestamp_sec: float
    score: float
    is_anomaly: bool
    reconstructed_image_rgb: Optional[np.ndarray] = None


class AnomalyScorer:
    """Computes anomaly scores from Autoencoder reconstruction or statistical baselines."""

    def __init__(
        self,
        model: ConvAutoencoder,
        threshold: float,
        device: str = "cpu"
    ):
        self.model = model
        self.threshold = threshold
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def score_frames(
        self,
        frames_tensor: torch.Tensor,
        timestamps_sec: List[float],
        frame_indices: List[int],
        batch_size: int = 32
    ) -> List[FrameScore]:
        """Compute anomaly scores for a sequence of frames."""
        results: List[FrameScore] = []
        n_samples = frames_tensor.size(0)

        with torch.no_grad():
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                batch = frames_tensor[start_idx:end_idx].to(self.device)

                errors, recons = self.model.get_frame_reconstruction_errors(batch)
                errors_np = errors.cpu().numpy()
                recons_np = recons.cpu().permute(0, 2, 3, 1).numpy() # [B, H, W, 3]

                for i, sample_idx in enumerate(range(start_idx, end_idx)):
                    err_val = float(errors_np[i])
                    is_anom = bool(err_val >= self.threshold)
                    # Convert recon to uint8 [0..255]
                    recon_uint8 = np.clip(recons_np[i] * 255.0, 0, 255).astype(np.uint8)

                    results.append(
                        FrameScore(
                            frame_index=frame_indices[sample_idx],
                            sample_index=sample_idx,
                            timestamp_sec=timestamps_sec[sample_idx],
                            score=round(err_val, 6),
                            is_anomaly=is_anom,
                            reconstructed_image_rgb=recon_uint8
                        )
                    )

        logger.debug("Scored %d frames (anomalous flagged: %d)", len(results), sum(1 for r in results if r.is_anomaly))
        return results
