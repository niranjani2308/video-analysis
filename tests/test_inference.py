"""Unit tests for inference, event grouping, and metrics."""
import torch
from backend.src.engine.inference.anomaly_scorer import AnomalyScorer
from backend.src.engine.inference.event_detector import EventDetector
from backend.src.engine.inference.predictor import VideoAnomalyPredictor
from backend.src.engine.models.autoencoder import ConvAutoencoder
from backend.src.engine.evaluation.metrics import compute_anomaly_metrics


def test_event_detector_grouping(temp_dir):
    from backend.src.engine.inference.anomaly_scorer import FrameScore
    from backend.src.engine.preprocessing.frame_extractor import ExtractedFrame
    import numpy as np

    detector = EventDetector(min_event_duration_sec=0.2, max_merge_gap_sec=0.5, evidence_dir=temp_dir)

    dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)
    dummy_tensor = torch.zeros(3, 128, 128)

    # 10 frames: frames 2, 3, 4 are anomalous
    frame_scores = []
    extracted = []
    for i in range(10):
        t = i * 0.2
        is_anom = (2 <= i <= 4)
        score = 0.5 if is_anom else 0.01
        frame_scores.append(FrameScore(frame_index=i, sample_index=i, timestamp_sec=t, score=score, is_anomaly=is_anom))
        extracted.append(ExtractedFrame(frame_index=i, sample_index=i, timestamp_sec=t, image_rgb=dummy_img, tensor=dummy_tensor))

    events = detector.detect_events(frame_scores, extracted, video_id="test_vid")
    assert len(events) == 1
    evt = events[0]
    assert evt.video_id == "test_vid"
    assert evt.start_sec == 0.4
    assert evt.end_sec == 0.8
    assert evt.peak_score == 0.5


def test_anomaly_metrics():
    y_true = [0, 0, 0, 1, 1, 1, 0, 0]
    y_scores = [0.01, 0.02, 0.01, 0.85, 0.90, 0.80, 0.03, 0.02]

    metrics = compute_anomaly_metrics(y_true, y_scores, threshold=0.5, video_durations_sec=8.0)
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["false_positives"] == 0
