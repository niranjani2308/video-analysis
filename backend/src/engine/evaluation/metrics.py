"""Standardized metrics computation for video anomaly detection."""
from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, precision_score, recall_score, f1_score

from backend.src.engine.utils.logger import get_logger

logger = get_logger("metrics")


def compute_anomaly_metrics(
    y_true: List[int],
    y_scores: List[float],
    threshold: float,
    video_durations_sec: float = 0.0
) -> Dict[str, Any]:
    """
    Compute frame-level detection metrics without fabricating values:
    - ROC-AUC
    - PR-AUC
    - Precision, Recall, F1 at given threshold
    - False Alarm Rate (false alarms per hour)
    """
    y_true_arr = np.array(y_true, dtype=int)
    y_scores_arr = np.array(y_scores, dtype=float)

    # Predictions at threshold
    y_pred_arr = (y_scores_arr >= threshold).astype(int)

    unique_classes = np.unique(y_true_arr)
    has_both_classes = len(unique_classes) == 2

    # ROC-AUC
    if has_both_classes:
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_scores_arr))
        except Exception:
            roc_auc = None
        # PR-AUC
        try:
            p, r, _ = precision_recall_curve(y_true_arr, y_scores_arr)
            pr_auc = float(auc(r, p))
        except Exception:
            pr_auc = None
    else:
        roc_auc = None
        pr_auc = None

    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    # False alarm rate calculation
    false_positives = int(np.sum((y_pred_arr == 1) & (y_true_arr == 0)))
    total_negatives = int(np.sum(y_true_arr == 0))

    if video_durations_sec > 0:
        hours = video_durations_sec / 3600.0
        false_alarms_per_hour = round(false_positives / hours, 2)
    else:
        false_alarms_per_hour = None

    return {
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else "N/A (Single class in evaluation)",
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else "N/A (Single class in evaluation)",
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "threshold": round(threshold, 6),
        "total_evaluated_frames": int(len(y_true_arr)),
        "ground_truth_positives": int(np.sum(y_true_arr == 1)),
        "ground_truth_negatives": total_negatives,
        "false_positives": false_positives,
        "false_alarms_per_hour": false_alarms_per_hour
    }



def count_event_matches(predicted, annotated):
    """Find the largest one-to-one matching of overlapping events within one clip."""
    assigned = {}

    def match(prediction, visited):
        start, end = predicted[prediction]
        for index, (actual_start, actual_end) in enumerate(annotated):
            if index in visited or end < actual_start or actual_end < start:
                continue
            visited.add(index)
            if index not in assigned or match(assigned[index], visited):
                assigned[index] = prediction
                return True
        return False

    return sum(match(index, set()) for index in range(len(predicted)))
