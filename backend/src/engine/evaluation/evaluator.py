"""Benchmark evaluation script comparing ConvAutoencoder, ConvLSTM, and Statistical Baseline."""
import os
import time
import argparse
import json
import hashlib
from pathlib import Path
import yaml
from typing import Dict, Any, List, Tuple
import numpy as np
import torch

from backend.src.engine.datasets.synthetic_generator import create_synthetic_video
from backend.src.engine.models.autoencoder import load_checkpoint
from backend.src.engine.models.conv_lstm import load_conv_lstm_checkpoint
from backend.src.engine.models.statistical_baseline import StatisticalBaseline
from backend.src.engine.inference.temporal_scorer import TemporalAnomalyScorer
from backend.src.engine.inference.event_detector import EventDetector
from backend.src.engine.inference.anomaly_scorer import FrameScore
from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor
from backend.src.engine.evaluation.metrics import compute_anomaly_metrics, count_event_matches
from backend.src.engine.utils.logger import get_logger

logger = get_logger("evaluator")


def load_ucsd_benchmark_set(annotations_path: str = "data/annotations/ucsd_ped2_annotations.json") -> List[Dict[str, Any]]:
    """Load real UCSDped2 test clips and ground-truth anomaly windows if available."""
    if not os.path.exists(annotations_path):
        return []

    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = []
    for entry in data.get("annotations", []):
        v_path = entry["video_path"]
        if not os.path.exists(v_path):
            continue
        windows = [
            (float(evt["start_sec"]), float(evt["end_sec"]))
            for evt in entry.get("ground_truth_events", [])
        ]
        items.append({
            "path": v_path,
            "anomaly_windows": windows,
            "sequence": entry.get("sequence", os.path.basename(v_path))
        })
    return items


def generate_benchmark_test_set(test_dir: str) -> List[Dict[str, Any]]:
    """Generate or retrieve labeled synthetic test clips as fallback."""
    os.makedirs(test_dir, exist_ok=True)
    benchmarks = [
        {"filename": "test_normal_smooth.mp4", "duration_sec": 4.0, "anomaly_window": None, "type": "normal"},
        {"filename": "test_erratic_motion.mp4", "duration_sec": 4.0, "anomaly_window": (1.5, 3.0), "type": "erratic_motion"},
        {"filename": "test_box_intruder.mp4", "duration_sec": 4.0, "anomaly_window": (1.0, 2.5), "type": "box_intruder"},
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
            "anomaly_windows": [b["anomaly_window"]] if b["anomaly_window"] else [],
            "sequence": b["filename"]
        })
    return items


def calibrate_stat_threshold_from_val(
    stat_model: StatisticalBaseline,
    preprocessor: VideoPreprocessor,
    manifest_path: str = "data/splits/manifest.json",
    percentile: float = 95.0
) -> float:
    """Calibrate StatisticalBaseline strictly on validation normal clips (no test leakage)."""
    if not os.path.exists(manifest_path):
        return 0.05
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    val_tensors = []
    for item in manifest.get("splits", {}).get("val", []):
        v_path = item.get("path", "")
        if os.path.exists(v_path):
            _, _, tensor_batch = preprocessor.process_video(v_path)
            val_tensors.append(tensor_batch)

    if not val_tensors:
        return 0.05
    return stat_model.calibrate(val_tensors, percentile=percentile)


def fingerprint(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_ucsd(split_path: str, annotations_file: str):
    """Validate the exact local benchmark inputs before scoring any clips."""
    manifest = json.loads(Path(split_path).read_text(encoding="utf-8"))
    if fingerprint(annotations_file) != manifest["annotations_sha256"]:
        raise ValueError(f"UCSD annotations do not match the frozen split: {annotations_file}")

    seen = set()
    splits = {}
    for name in ("train", "val", "test", "official_test"):
        splits[name] = []
        for item in manifest["splits"][name]:
            path = item["path"]
            digest = fingerprint(path)
            if digest != item["sha256"] or digest in seen:
                raise ValueError(f"Changed or duplicate UCSD clip: {path}")
            seen.add(digest)
            splits[name].append(Path(path).resolve())
    videos = load_ucsd_benchmark_set(annotations_file)
    if not splits["val"] or not videos or [Path(v["path"]).resolve() for v in videos] != splits["official_test"]:
        raise ValueError("UCSD test annotations or validation clips do not match the frozen split.")
    return videos, splits["val"]


def evaluate(
    config_path: str = "configs/model.yaml",
    *,
    smoke: bool = False,
    split_path: str = "configs/ucsd_ped2_split.json",
    report_file: str | None = None,
):
    """Run benchmark evaluation across ConvAutoencoder, ConvLSTM (if available), and StatisticalBaseline."""
    with open(config_path, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    dataset_cfg_path = "configs/dataset.yaml"
    if os.path.exists(dataset_cfg_path):
        with open(dataset_cfg_path, "r", encoding="utf-8") as f:
            ds_cfg = yaml.safe_load(f)["dataset"]
        target_fps = float(ds_cfg.get("target_fps", 5.0))
        frame_size = tuple(ds_cfg.get("frame_size", [128, 128]))
        annotations_file = ds_cfg.get("annotations_file", "data/annotations/ucsd_ped2_annotations.json")
    else:
        target_fps = 5.0
        frame_size = (128, 128)
        annotations_file = "data/annotations/ucsd_ped2_annotations.json"

    if smoke:
        test_videos = generate_benchmark_test_set("data/raw/benchmark_test")
        eval_dataset_name = "synthetic_benchmark"
    else:
        test_videos, validation_paths = load_frozen_ucsd(split_path, annotations_file)
        eval_dataset_name = "ucsd_ped2"

    checkpoint_path = model_cfg["model"].get("checkpoint_path", "experiments/checkpoints/best_autoencoder.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Train model first.")

    device = "cpu"
    autoencoder, ckpt = load_checkpoint(checkpoint_path, device=device)
    ae_threshold = float(ckpt.get("calibrated_threshold", 0.005))

    conv_lstm_path = "experiments/checkpoints/best_conv_lstm.pt"
    conv_lstm_scorer = None
    conv_lstm_threshold = None
    if not smoke or os.path.exists(conv_lstm_path):
        conv_lstm_model, cl_ckpt = load_conv_lstm_checkpoint(conv_lstm_path, device=device)
        conv_lstm_threshold = float(cl_ckpt.get("calibrated_threshold", 0.02))
        conv_lstm_scorer = TemporalAnomalyScorer(
            model=conv_lstm_model,
            threshold=conv_lstm_threshold,
            seq_length=conv_lstm_model.seq_length,
            device=device
        )

    preprocessor = VideoPreprocessor(target_fps=target_fps, frame_size=frame_size)

    logger.info("Evaluating on '%s' (%d test videos)", eval_dataset_name, len(test_videos))

    stat_model = StatisticalBaseline()
    if smoke:
        stat_threshold = calibrate_stat_threshold_from_val(stat_model, preprocessor)
    else:
        for name, checkpoint in (("ConvAutoencoder", ckpt), ("ConvLSTM", cl_ckpt)):
            metadata = checkpoint.get("metadata", {})
            if (metadata.get("target_fps") != target_fps
                    or tuple(checkpoint["model_config"]["frame_size"]) != frame_size
                    or metadata.get("dataset_source") != eval_dataset_name
                    or "calibrated_threshold" not in checkpoint):
                raise ValueError(f"{name} checkpoint metadata does not match the UCSD benchmark.")
        validation = [preprocessor.process_video(str(path)) for path in validation_paths]
        percentile = float(model_cfg.get("scoring", {}).get("percentile_value", 95.0))
        stat_threshold = stat_model.calibrate([batch for _, _, batch in validation], percentile=percentile)
        temporal_errors = [
            score.score for _, frames, _ in validation
            for score in conv_lstm_scorer.score_video_frames(frames)
        ]
        conv_lstm_threshold = float(np.percentile(temporal_errors, percentile))
        conv_lstm_scorer.threshold = conv_lstm_threshold

    event_detector = EventDetector()
    event_counts = {}
    annotated_events = 0

    ae_scores_all: List[float] = []
    cl_scores_all: List[float] = []
    stat_scores_all: List[float] = []
    y_true_all: List[int] = []
    total_duration_sec = 0.0

    ae_time_sec = 0.0
    cl_time_sec = 0.0
    stat_time_sec = 0.0

    for item in test_videos:
        v_path = item["path"]
        windows: List[Tuple[float, float]] = item.get("anomaly_windows", [])

        metadata, frames, tensor_batch = preprocessor.process_video(v_path)
        total_duration_sec += metadata.duration_sec

        # Frame-level ground truth labels
        for f in frames:
            t = f.timestamp_sec
            is_anom = 1 if any(w[0] <= t <= w[1] for w in windows) else 0
            y_true_all.append(is_anom)

        # ConvAutoencoder scoring + timing
        t0 = time.perf_counter()
        with torch.no_grad():
            errors, _ = autoencoder.get_frame_reconstruction_errors(tensor_batch)
            ae_scores = errors.cpu().tolist()
            ae_scores_all.extend(ae_scores)
        ae_time_sec += (time.perf_counter() - t0)

        # ConvLSTM scoring + timing
        if conv_lstm_scorer is not None:
            t0 = time.perf_counter()
            cl_frame_scores = conv_lstm_scorer.score_video_frames(frames)
            cl_scores_all.extend([fs.score for fs in cl_frame_scores])
            cl_time_sec += (time.perf_counter() - t0)

        # StatisticalBaseline scoring + timing
        t0 = time.perf_counter()
        stat_scores = stat_model.score_frames(tensor_batch)
        stat_scores_all.extend(stat_scores.tolist())
        stat_time_sec += (time.perf_counter() - t0)

        annotated_events += len(windows)
        score_sets = {
            "ConvAutoencoder": (ae_scores, ae_threshold),
            "StatisticalBaseline": (stat_scores, stat_threshold),
        }
        if conv_lstm_scorer is not None:
            score_sets["ConvLSTM"] = ([score.score for score in cl_frame_scores], conv_lstm_threshold)

        for name, (scores, threshold) in score_sets.items():
            flags = [
                FrameScore(
                    frame_index=frame.frame_index,
                    sample_index=frame.sample_index,
                    timestamp_sec=frame.timestamp_sec,
                    score=float(score),
                    is_anomaly=bool(score >= threshold),
                    reconstructed_image_rgb=None,
                )
                for frame, score in zip(frames, scores, strict=True)
            ]
            events = event_detector.detect_events(flags, frames, item["sequence"], save_evidence=False)
            matches = count_event_matches([(event.start_sec, event.end_sec) for event in events], windows)
            counts = event_counts.setdefault(name, {"matched": 0, "false_events": 0})
            counts["matched"] += matches
            counts["false_events"] += len(events) - matches

    n_frames = max(1, len(y_true_all))

    ae_metrics = compute_anomaly_metrics(y_true_all, ae_scores_all, ae_threshold, total_duration_sec)
    ae_metrics["latency_ms_per_frame"] = round((ae_time_sec / n_frames) * 1000, 3)
    ae_metrics["inference_fps"] = round(n_frames / max(1e-6, ae_time_sec), 2)

    stat_metrics = compute_anomaly_metrics(y_true_all, stat_scores_all, stat_threshold, total_duration_sec)
    stat_metrics["latency_ms_per_frame"] = round((stat_time_sec / n_frames) * 1000, 3)
    stat_metrics["inference_fps"] = round(n_frames / max(1e-6, stat_time_sec), 2)

    report: Dict[str, Any] = {
        "dataset": eval_dataset_name,
        "ConvAutoencoder": ae_metrics,
        "StatisticalBaseline": stat_metrics,
        "total_test_videos": len(test_videos),
        "total_duration_sec": round(total_duration_sec, 2),
    }

    if conv_lstm_scorer is not None and cl_scores_all:
        cl_metrics = compute_anomaly_metrics(y_true_all, cl_scores_all, conv_lstm_threshold, total_duration_sec)
        cl_metrics["latency_ms_per_frame"] = round((cl_time_sec / n_frames) * 1000, 3)
        cl_metrics["inference_fps"] = round(n_frames / max(1e-6, cl_time_sec), 2)
        report["ConvLSTM"] = cl_metrics

    for name, counts in event_counts.items():
        report[name]["event_metrics"] = {
            **counts,
            "annotated_events": annotated_events,
            "event_recall": round(counts["matched"] / annotated_events, 4) if annotated_events else None,
            "false_events_per_hour": round(counts["false_events"] * 3600 / total_duration_sec, 2),
        }
    report["event_settings"] = {
        "matching": "one-to-one overlap within each video",
        "min_event_duration_sec": event_detector.min_event_duration_sec,
        "max_merge_gap_sec": event_detector.max_merge_gap_sec,
    }

    if not smoke:
        report["provenance"] = {
            "split": {"path": split_path, "sha256": fingerprint(split_path)},
            "annotations": {"path": annotations_file, "sha256": fingerprint(annotations_file)},
            "preprocessing": {"target_fps": target_fps, "frame_size": frame_size},
            "checkpoints": {
                name: {"path": path, "sha256": fingerprint(path)}
                for name, path in (("ConvAutoencoder", checkpoint_path), ("ConvLSTM", conv_lstm_path))
            },
            "validation_percentile": percentile,
            "conv_lstm_calibration": "overlapping inference windows averaged per frame",
        }

    if report_file is None:
        filename = "evaluation_smoke.json" if smoke else "evaluation_report.json"
        report_file = os.path.join("experiments", "results", filename)
    Path(report_file).parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Evaluation report saved to %s", report_file)

    # Summary table
    models_to_print = [k for k in ("ConvAutoencoder", "ConvLSTM", "StatisticalBaseline") if k in report]
    col_w = 20
    header = f"{'Metric':<24} | " + " | ".join(f"{m:<{col_w}}" for m in models_to_print)
    print("\n" + "=" * len(header))
    print(f"Benchmark Evaluation Results ({eval_dataset_name}: {len(test_videos)} videos, {n_frames} frames)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for label, key in [
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1 Score", "f1_score"),
        ("Threshold", "threshold"),
        ("False Frames / Hour", "false_alarms_per_hour"),
        ("Event Recall", "event_recall"),
        ("False Events / Hour", "false_events_per_hour"),
        ("Latency (ms/frame)", "latency_ms_per_frame"),
        ("Inference FPS", "inference_fps"),
    ]:
        values = [report[m].get(key, report[m]["event_metrics"].get(key)) for m in models_to_print]
        row = f"{label:<24} | " + " | ".join(f"{str(value):<{col_w}}" for value in values)
        print(row)
    print("=" * len(header) + "\n")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Video Anomaly Detection Models")
    parser.add_argument("--config", default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--smoke", action="store_true", help="Run the synthetic smoke benchmark")
    parser.add_argument("--split", default="configs/ucsd_ped2_split.json", help="Frozen UCSD split")
    parser.add_argument("--output", help="Override the report path")
    args = parser.parse_args()
    evaluate(args.config, smoke=args.smoke, split_path=args.split, report_file=args.output)
