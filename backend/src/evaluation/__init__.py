"""Evaluation package initialization."""
from backend.src.evaluation.metrics import compute_anomaly_metrics
from backend.src.evaluation.evaluator import evaluate

__all__ = ["compute_anomaly_metrics", "evaluate"]
