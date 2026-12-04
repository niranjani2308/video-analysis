"""Compare the original and multi-scene spatial models on held-out UCSD clips."""
import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from backend.src.engine.datasets.ucsd_two_scene import MANIFEST
from backend.src.engine.evaluation.evaluator import fingerprint
from backend.src.engine.evaluation.metrics import compute_anomaly_metrics, count_event_matches
from backend.src.engine.inference.anomaly_scorer import AnomalyScorer
from backend.src.engine.inference.event_detector import EventDetector
from backend.src.engine.models.autoencoder import load_checkpoint
from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor


CHECKPOINTS = {
    "ped2_only": "experiments/checkpoints/best_autoencoder.pt",
    "ped1_and_ped2": "experiments/checkpoints/ucsd_two_scene/best_autoencoder.pt",
}
REPORT = Path("experiments/results/ucsd_two_scene_evaluation.json")


def calibrate_by_scene(scorer, validation_clips, preprocessor, percentile=95):
    """Set one threshold per scene using only its normal validation clips."""
    errors = defaultdict(list)
    for clip in validation_clips:
        if fingerprint(clip["path"]) != clip["sha256"]:
            raise ValueError(f"Changed validation clip: {clip['path']}")
        _, frames, tensors = preprocessor.process_video(clip["path"])
        scores = scorer.score_frames(
            tensors, [frame.timestamp_sec for frame in frames], [frame.frame_index for frame in frames],
        )
        errors[clip["scene"]].extend(score.score for score in scores)
    return {scene: float(np.percentile(scores, percentile)) for scene, scores in errors.items()}


def evaluate(manifest_path=MANIFEST, checkpoints=CHECKPOINTS, report_path=REPORT, *, camera_model=None):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_clips = manifest["splits"]["official_test"]
    preprocessor = VideoPreprocessor(target_fps=5.0, frame_size=(128, 128))
    scorers = {}
    report = {"dataset": manifest["dataset"], "split_sha256": fingerprint(manifest_path), "checkpoints": {}, "scenes": {}}
    for name, path in checkpoints.items():
        model, checkpoint = load_checkpoint(path)
        metadata = checkpoint["metadata"]
        if metadata["target_fps"] != 5.0 or tuple(model.frame_size) != (128, 128):
            raise ValueError(f"Checkpoint preprocessing differs from this evaluation: {path}")
        if metadata.get("dataset_source") == manifest["dataset"] and metadata.get("split_sha256") != report["split_sha256"]:
            raise ValueError("The checkpoint was trained on a different split.")
        scorers[name] = AnomalyScorer(model, checkpoint["calibrated_threshold"])
        report["checkpoints"][name] = {"path": path, "sha256": fingerprint(path)}

    camera_thresholds = {}
    calibration_name = "scene_threshold"
    if camera_model:
        validation_clips = manifest["splits"]["val"]
        test_hashes = {clip["sha256"] for clip in test_clips}
        if any(clip["sha256"] in test_hashes for clip in validation_clips):
            raise ValueError("Validation and test clips must be separate.")
        camera_thresholds = calibrate_by_scene(scorers[camera_model], validation_clips, preprocessor)
        missing = {clip["scene"] for clip in test_clips} - camera_thresholds.keys()
        if missing:
            raise ValueError(f"No normal validation scores for: {', '.join(sorted(missing))}")
        report["camera_calibration"] = {
            "checkpoint": camera_model,
            "percentile": 95,
            "thresholds": camera_thresholds,
            "validation_clips_per_scene": {
                scene: sum(clip["scene"] == scene for clip in validation_clips) for scene in camera_thresholds
            },
        }

    detector = EventDetector()
    by_scene = defaultdict(list)
    for clip in test_clips:
        by_scene[clip["scene"]].append(clip)
    for scene, clips in by_scene.items():
        labels = []
        thresholds = {name: scorer.threshold for name, scorer in scorers.items()}
        if camera_model:
            thresholds[calibration_name] = camera_thresholds[scene]
        scores = {name: [] for name in thresholds}
        matches = dict.fromkeys(thresholds, 0)
        false_events = dict.fromkeys(thresholds, 0)
        duration = annotated_events = 0
        for clip in clips:
            if fingerprint(clip["path"]) != clip["sha256"]:
                raise ValueError(f"Changed test clip: {clip['path']}")
            metadata, frames, tensors = preprocessor.process_video(clip["path"])
            duration += metadata.duration_sec
            windows = clip["windows"]
            annotated_events += len(windows)
            times = [frame.timestamp_sec for frame in frames]
            indices = [frame.frame_index for frame in frames]
            labels.extend(int(any(start <= timestamp <= end for start, end in windows)) for timestamp in times)
            clip_scores = {name: scorer.score_frames(tensors, times, indices) for name, scorer in scorers.items()}
            if camera_model:
                cutoff = thresholds[calibration_name]
                clip_scores[calibration_name] = [
                    replace(score, is_anomaly=score.score >= cutoff) for score in clip_scores[camera_model]
                ]
            for name, frame_scores in clip_scores.items():
                scores[name].extend(frame.score for frame in frame_scores)
                events = detector.detect_events(frame_scores, frames, Path(clip["path"]).stem, save_evidence=False)
                matched = count_event_matches([(event.start_sec, event.end_sec) for event in events], windows)
                matches[name] += matched
                false_events[name] += len(events) - matched
        report["scenes"][scene] = {
            "test_clips": len(clips),
            "labeled_events": annotated_events,
            "duration_seconds": duration,
            "models": {
                name: {
                    **compute_anomaly_metrics(labels, scores[name], threshold, duration),
                    "matched_events": matches[name],
                    "event_recall": round(matches[name] / annotated_events, 4) if annotated_events else None,
                    "false_events": false_events[name],
                    "false_events_per_hour": round(false_events[name] * 3600 / duration, 2),
                }
                for name, threshold in thresholds.items()
            },
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-thresholds", action="store_true", help="Compare pooled and per-camera thresholds")
    args = parser.parse_args()
    if args.camera_thresholds:
        name = "ped1_and_ped2"
        evaluate(
            checkpoints={name: CHECKPOINTS[name]},
            camera_model=name,
            report_path=Path("experiments/results/ucsd_camera_calibration.json"),
        )
    else:
        evaluate()
