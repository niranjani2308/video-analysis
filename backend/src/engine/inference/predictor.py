"""High-level video anomaly analysis engine supporting both Spatial and ConvLSTM models."""
import os
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import torch

from backend.src.engine.ingestion.video_loader import VideoMetadata
from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor
from backend.src.engine.preprocessing.frame_extractor import ExtractedFrame
from backend.src.engine.inference.alert_confirmation import confirm_frame_runs
from backend.src.engine.models.statistical_baseline import StatisticalBaseline
from backend.src.engine.models.autoencoder import ConvAutoencoder, load_checkpoint
from backend.src.engine.models.conv_lstm import SpatioTemporalAutoencoder, load_conv_lstm_checkpoint
from backend.src.engine.inference.anomaly_scorer import AnomalyScorer, FrameScore
from backend.src.engine.inference.temporal_scorer import TemporalAnomalyScorer
from backend.src.engine.inference.event_detector import EventDetector, AnomalyEvent
from backend.src.engine.utils.logger import get_logger

logger = get_logger("predictor")


@dataclass
class VideoAnalysisResult:
    """Complete results of video anomaly inference."""
    video_id: str
    metadata: VideoMetadata
    threshold_used: float
    timeline: List[Dict[str, Any]]
    events: List[AnomalyEvent]
    total_frames_analyzed: int
    anomalous_frames_count: int
    inference_duration_sec: float
    fps_throughput: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "metadata": self.metadata.to_dict(),
            "threshold_used": self.threshold_used,
            "timeline": self.timeline,
            "events": [e.to_dict() for e in self.events],
            "total_frames_analyzed": self.total_frames_analyzed,
            "anomalous_frames_count": self.anomalous_frames_count,
            "inference_duration_sec": self.inference_duration_sec,
            "fps_throughput": self.fps_throughput
        }


class VideoAnomalyPredictor:
    """Predictor integrating preprocessing, autoencoder/ConvLSTM inference, and event detection."""

    def __init__(
        self,
        checkpoint_path: str = "experiments/checkpoints/best_autoencoder.pt",
        device: str = "cpu",
        target_fps: float = 5.0,
        frame_size: tuple = (128, 128),
        threshold_override: Optional[float] = None,
        motion_profile: Optional[str] = None,
        confirmation_frames: int = 2
    ):
        self.device = device
        self.target_fps = target_fps
        self.frame_size = frame_size
        self.preprocessor = VideoPreprocessor(target_fps=target_fps, frame_size=frame_size)

        self.event_detector = EventDetector()
        self.motion = None
        if motion_profile is not None:
            if threshold_override is None or threshold_override <= 0:
                raise ValueError("Frame differencing requires a positive calibrated threshold.")
            self.model_type = f"FrameDifference ({motion_profile})"
            self.motion = StatisticalBaseline()
            self.calibrated_threshold = threshold_override
            self.confirmation_frames = confirmation_frames
            return

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

        # Detect checkpoint model type
        raw_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.model_type = raw_ckpt.get("model_type", "ConvAutoencoder")

        if self.model_type == "SpatioTemporalAutoencoder":
            self.model, checkpoint_data = load_conv_lstm_checkpoint(checkpoint_path, device=device)
            self.calibrated_threshold = threshold_override or checkpoint_data.get("calibrated_threshold", 0.02)
            self.temporal_scorer = TemporalAnomalyScorer(
                model=self.model,
                threshold=self.calibrated_threshold,
                seq_length=self.model.seq_length,
                device=device
            )
            self.spatial_scorer = None
        else:
            self.model, checkpoint_data = load_checkpoint(checkpoint_path, device=device)
            self.calibrated_threshold = threshold_override or checkpoint_data.get("calibrated_threshold", 0.02)
            self.spatial_scorer = AnomalyScorer(
                model=self.model,
                threshold=self.calibrated_threshold,
                device=device
            )
            self.temporal_scorer = None

        logger.info("Initialized VideoAnomalyPredictor [%s] with threshold: %.5f", self.model_type, self.calibrated_threshold)

    def analyze_video(self, video_path: str, video_id: Optional[str] = None) -> VideoAnalysisResult:
        """Run complete anomaly detection workflow on video file."""
        t0 = time.time()
        video_id = video_id or os.path.splitext(os.path.basename(video_path))[0]

        metadata, frames, tensor_batch = self.preprocessor.process_video(video_path)

        t_infer_start = time.time()
        if self.motion is not None:
            values = self.motion.score_frames(tensor_batch).tolist()
            raw_scores = [
                FrameScore(frame.frame_index, frame.sample_index, frame.timestamp_sec,
                           score, score >= self.calibrated_threshold)
                for frame, score in zip(frames, values, strict=True)
            ]
            frame_scores = confirm_frame_runs(raw_scores, self.confirmation_frames)
        elif self.model_type == "SpatioTemporalAutoencoder":
            frame_scores = self.temporal_scorer.score_video_frames(frames)
        else:
            timestamps = [f.timestamp_sec for f in frames]
            frame_indices = [f.frame_index for f in frames]
            frame_scores = self.spatial_scorer.score_frames(tensor_batch, timestamps, frame_indices)

        infer_duration = max(0.001, time.time() - t_infer_start)
        fps_throughput = len(frames) / infer_duration

        events = self.event_detector.detect_events(frame_scores, frames, video_id)

        timeline = [
            {
                "frame_index": s.frame_index,
                "timestamp_sec": s.timestamp_sec,
                "score": s.score,
                "is_anomaly": s.is_anomaly
            }
            for s in frame_scores
        ]

        anom_count = sum(1 for s in frame_scores if s.is_anomaly)
        total_time = time.time() - t0

        logger.info(
            "Analyzed %s [%s]: %d frames in %.2fs (%.1f FPS), %d events detected",
            video_id, self.model_type, len(frames), total_time, fps_throughput, len(events)
        )

        return VideoAnalysisResult(
            video_id=video_id,
            metadata=metadata,
            threshold_used=self.calibrated_threshold,
            timeline=timeline,
            events=events,
            total_frames_analyzed=len(frames),
            anomalous_frames_count=anom_count,
            inference_duration_sec=round(infer_duration, 4),
            fps_throughput=round(fps_throughput, 2)
        )
