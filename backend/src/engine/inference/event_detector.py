"""Cluster contiguous flagged frames into candidate anomaly event intervals."""
import os
import uuid
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import numpy as np

from backend.src.engine.inference.anomaly_scorer import FrameScore
from backend.src.engine.preprocessing.frame_extractor import ExtractedFrame
from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor
from backend.src.engine.utils.logger import get_logger

logger = get_logger("event_detector")


@dataclass
class AnomalyEvent:
    """Structured candidate anomaly event window."""
    event_id: str
    video_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    peak_score: float
    mean_score: float
    peak_timestamp_sec: float
    peak_frame_index: int
    evidence_frame_path: str
    review_status: str = "unreviewed" # unreviewed, confirmed, false_alert, uncertain
    review_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventDetector:
    """Groups consecutive anomalous frames into temporally coherent events."""

    def __init__(
        self,
        min_event_duration_sec: float = 0.4,
        max_merge_gap_sec: float = 0.8,
        evidence_dir: str = "data/processed/evidence"
    ):
        self.min_event_duration_sec = min_event_duration_sec
        self.max_merge_gap_sec = max_merge_gap_sec
        self.evidence_dir = evidence_dir

    def detect_events(
        self,
        frame_scores: List[FrameScore],
        extracted_frames: List[ExtractedFrame],
        video_id: str,
        *,
        save_evidence: bool = True
    ) -> List[AnomalyEvent]:
        """Detect and cluster contiguous anomalous frame windows."""
        if not frame_scores:
            return []

        # Find raw intervals of contiguous flagged frames
        intervals: List[List[int]] = []
        current_cluster: List[int] = []

        for idx, item in enumerate(frame_scores):
            if item.is_anomaly:
                current_cluster.append(idx)
            else:
                if current_cluster:
                    intervals.append(current_cluster)
                    current_cluster = []
        if current_cluster:
            intervals.append(current_cluster)

        if not intervals:
            return []

        # Merge clusters separated by small gaps <= max_merge_gap_sec
        merged_clusters: List[List[int]] = []
        cluster_acc = list(intervals[0])

        for next_cluster in intervals[1:]:
            last_idx = cluster_acc[-1]
            first_idx = next_cluster[0]
            gap_sec = frame_scores[first_idx].timestamp_sec - frame_scores[last_idx].timestamp_sec
            if gap_sec <= self.max_merge_gap_sec:
                # Merge
                cluster_acc.extend(range(last_idx + 1, first_idx))
                cluster_acc.extend(next_cluster)
            else:
                merged_clusters.append(cluster_acc)
                cluster_acc = list(next_cluster)
        if cluster_acc:
            merged_clusters.append(cluster_acc)

        events: List[AnomalyEvent] = []
        if save_evidence:
            os.makedirs(self.evidence_dir, exist_ok=True)

        for cluster in merged_clusters:
            start_sec = frame_scores[cluster[0]].timestamp_sec
            end_sec = frame_scores[cluster[-1]].timestamp_sec
            duration_sec = round(max(0.1, end_sec - start_sec), 3)

            # Filter out tiny noise blips
            if duration_sec < self.min_event_duration_sec and len(cluster) == 1:
                continue

            scores = [frame_scores[i].score for i in cluster]
            peak_score = float(max(scores))
            mean_score = float(np.mean(scores))

            # Find peak frame index
            peak_local_idx = int(np.argmax(scores))
            peak_sample_idx = cluster[peak_local_idx]
            peak_timestamp = frame_scores[peak_sample_idx].timestamp_sec
            peak_frame_idx = frame_scores[peak_sample_idx].frame_index

            event_id = f"evt_{uuid.uuid4().hex[:8]}"
            evidence_file_name = f"{video_id}_{event_id}_peak.jpg"
            evidence_path = os.path.join(self.evidence_dir, evidence_file_name)

            # Save peak evidence frame image
            peak_frame_img = extracted_frames[peak_sample_idx].image_rgb
            if save_evidence:
                VideoPreprocessor.save_evidence_frame(peak_frame_img, evidence_path)

            events.append(
                AnomalyEvent(
                    event_id=event_id,
                    video_id=video_id,
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    duration_sec=duration_sec,
                    peak_score=round(peak_score, 6),
                    mean_score=round(mean_score, 6),
                    peak_timestamp_sec=round(peak_timestamp, 3),
                    peak_frame_index=peak_frame_idx,
                    evidence_frame_path=evidence_path if save_evidence else "",
                    review_status="unreviewed"
                )
            )

        logger.info("Detected %d candidate events for video %s", len(events), video_id)
        return events
