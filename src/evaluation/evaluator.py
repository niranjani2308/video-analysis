"""Benchmark evaluation script comparing Autoencoder vs Statistical Baseline."""
import os
import argparse
import json
import yaml
from typing import Dict, Any, List
import numpy as np
import torch

from src.datasets.synthetic_generator import create_synthetic_video
from src.models.autoencoder import load_checkpoint
from src.models.statistical_baseline import StatisticalBaseline
from src.preprocessing.video_preprocessor import VideoPreprocessor
from src.evaluation.metrics import compute_anomaly_metrics
from src.utils.logger import get_logger

logger = get_logger("evaluator")


def generate_benchmark_test_set(test_dir: str) -> List[Dict[str, Any]]:
    """Generate or retrieve labeled benchmark test videos with known ground-truth anomaly windows."""
    os.makedirs(test_dir, exist_ok=True)
    benchmarks = [
        {
            "filename": "test_normal_smooth.mp4",
            "duration_sec": 4.0,
            "anomaly_window": None,
            "type": "normal"
        },
        {
            "filename": "test_erratic_motion.mp4",
            "duration_sec": 4.0,
            "anomaly_window": (1.5, 3.0),
            "type": "erratic_motion"
        },
        {
            "filename": "test_box_intruder.mp4",
            "duration_sec": 4.0,
            "anomaly_window": (1.0, 2.5),
            "type": "box_intruder"
        },
    ]

    items = []
    for b in benchmarks:
        path = os.path.join(test_dir, b["filename"])
        if not os.path.exists(path):
            create_synthetic_video(
                output_path=path,
                duration_sec=b["duration_sec"],
                fps=15,
                anomaly_window=b["anomaly_window"],
                anomaly_type=b["type"]
            )
        items.append({
            "path": path,
            "anomaly_window": b["anomaly_window"],
            "duration_sec": b["duration_sec"]
        })
    return items


def evaluate(config_path: str = "configs/model.yaml"):
    """Run benchmark evaluation and generate metric reports."""
    with open(config_path, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    checkpoint_path = model_cfg["model"].get("checkpoint_path", "experiments/checkpoints/best_autoencoder.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Train model first.")

    device = "cpu"
    autoencoder, ckpt = load_checkpoint(checkpoint_path, device=device)
    threshold = float(ckpt.get("calibrated_threshold", 0.005))

    preprocessor = VideoPreprocessor(target_fps=5.0, frame_size=(128, 128))
    test_videos = generate_benchmark_test_set("data/raw/benchmark_test")

    ae_scores_all: List[float] = []
    stat_scores_all: List[float] = []
    y_true_all: List[int] = []
    total_duration_sec = 0.0

    stat_model = StatisticalBaseline()

    for item in test_videos:
        v_path = item["path"]
        w = item["anomaly_window"]
        total_duration_sec += item["duration_sec"]

        metadata, frames, tensor_batch = preprocessor.process_video(v_path)

        # Ground truth labels per frame
        for f in frames:
            t = f.timestamp_sec
            is_anomaly = 1 if (w and w[0] <= t <= w[1]) else 0
            y_true_all.append(is_anomaly)

        # Autoencoder scores
        with torch.no_grad():
            errors, _ = autoencoder.get_frame_reconstruction_errors(tensor_batch)
            ae_scores_all.extend(errors.cpu().tolist())

        # Statistical baseline scores
        stat_scores = stat_model.score_frames(tensor_batch)
        stat_scores_all.extend(stat_scores.tolist())

    # Calibrate statistical baseline on normal frames for fair threshold
    normal_stat_scores = [s for s, y in zip(stat_scores_all, y_true_all) if y == 0]
    stat_threshold = float(np.percentile(normal_stat_scores, 95.0)) if normal_stat_scores else 0.05

    # Metrics
    ae_metrics = compute_anomaly_metrics(y_true_all, ae_scores_all, threshold, total_duration_sec)
    stat_metrics = compute_anomaly_metrics(y_true_all, stat_scores_all, stat_threshold, total_duration_sec)

    report = {
        "ConvAutoencoder": ae_metrics,
        "StatisticalBaseline": stat_metrics,
        "total_test_videos": len(test_videos),
        "total_duration_sec": total_duration_sec
    }

    # Save to experiments/results/evaluation_report.json
    out_dir = os.path.join("experiments", "results")
    os.makedirs(out_dir, exist_ok=True)
    report_file = os.path.join(out_dir, "evaluation_report.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Evaluation report saved to %s", report_file)

    # Print summary table
    print("\n" + "=" * 70)
    print("Intelligent Video Anomaly Detection — Benchmark Evaluation Results")
    print("=" * 70)
    print(f"{'Metric':<25} | {'ConvAutoencoder':<20} | {'StatisticalBaseline':<20}")
    print("-" * 70)
    print(f"{'ROC-AUC':<25} | {str(ae_metrics['roc_auc']):<20} | {str(stat_metrics['roc_auc']):<20}")
    print(f"{'PR-AUC':<25} | {str(ae_metrics['pr_auc']):<20} | {str(stat_metrics['pr_auc']):<20}")
    print(f"{'Precision':<25} | {str(ae_metrics['precision']):<20} | {str(stat_metrics['precision']):<20}")
    print(f"{'Recall':<25} | {str(ae_metrics['recall']):<20} | {str(stat_metrics['recall']):<20}")
    print(f"{'F1 Score':<25} | {str(ae_metrics['f1_score']):<20} | {str(stat_metrics['f1_score']):<20}")
    print(f"{'Threshold':<25} | {str(ae_metrics['threshold']):<20} | {str(stat_metrics['threshold']):<20}")
    print(f"{'False Alarms / Hour':<25} | {str(ae_metrics['false_alarms_per_hour']):<20} | {str(stat_metrics['false_alarms_per_hour']):<20}")
    print("=" * 70 + "\n")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Video Anomaly Detection Models")
    parser.add_argument("--config", default="configs/model.yaml", help="Path to model config")
    args = parser.parse_args()
    evaluate(args.config)
