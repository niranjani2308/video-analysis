"""Evaluate frame-difference alert confirmation on UCSD and Kaggle Avenue."""
from collections import defaultdict
import json
from pathlib import Path

from backend.src.engine.evaluation.evaluator import fingerprint
from backend.src.engine.evaluation.metrics import count_event_matches
from backend.src.engine.inference.alert_confirmation import confirm_frame_runs
from backend.src.engine.inference.anomaly_scorer import AnomalyScorer, FrameScore
from backend.src.engine.inference.event_detector import EventDetector
from backend.src.engine.models.autoencoder import load_checkpoint
from backend.src.engine.models.statistical_baseline import StatisticalBaseline
from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor


def measure(scores, frames, clip):
    """Count matched events, unmatched candidates and normal footage sent for review."""
    events = EventDetector().detect_events(scores, frames, Path(clip["path"]).stem, save_evidence=False)
    intervals = [(event.start_sec, event.end_sec) for event in events]
    windows = clip["windows"]
    matched = count_event_matches(intervals, windows)
    outside = sum(not any(start <= b and a <= end for a, b in windows) for start, end in intervals)
    normal_samples = sum(
        not any(a <= frame.timestamp_sec <= b for a, b in windows)
        and any(start <= frame.timestamp_sec <= end for start, end in intervals)
        for frame in frames
    )
    return {
        "matched": matched,
        "false_alerts": len(intervals) - matched,
        "outside_label": outside,
        "extra_overlaps": len(intervals) - matched - outside,
        "normal_samples_in_alerts": normal_samples,
    }


def evaluate():
    manifests = [Path("data/splits/ucsd_two_scene.json"), Path("data/splits/cuhk_avenue_kaggle.json")]
    preprocessor = VideoPreprocessor(target_fps=5, frame_size=(128, 128))
    motion = StatisticalBaseline()
    path = "experiments/checkpoints/cuhk_avenue_trained/best_autoencoder.pt"
    model, checkpoint = load_checkpoint(path)
    autoencoder = AnomalyScorer(model, checkpoint["calibrated_threshold"])
    report = {"sample_fps": 5, "event_grouping": "existing EventDetector defaults",
              "matching": "inclusive one-to-one overlap",
              "motion_threshold_percentile": 95,
              "avenue_checkpoint": {"path": path, "sha256": fingerprint(path)},
              "scenes": {}}
    for manifest_path in manifests:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]
        validation_hashes = {entry["sha256"] for entry in raw["val"]}
        if validation_hashes & {entry["sha256"] for entry in raw["official_test"]}:
            raise ValueError("Validation and test clips must be separate.")
        for entry in raw["val"] + raw["official_test"]:
            if fingerprint(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Changed video: {entry['path']}")
        for scene in dict.fromkeys(clip["scene"] for clip in raw["official_test"]):
            validation = [clip for clip in raw["val"] if clip["scene"] == scene]
            tests = [clip for clip in raw["official_test"] if clip["scene"] == scene]
            if not validation:
                raise ValueError(f"No validation clips for {scene}")
            threshold = motion.calibrate([preprocessor.process_video(clip["path"])[2] for clip in validation])
            results = defaultdict(lambda: defaultdict(int))
            details = {}
            for clip in tests:
                _, frames, tensors = preprocessor.process_video(clip["path"])
                values = motion.score_frames(tensors).tolist()
                scores = [FrameScore(frame.frame_index, frame.sample_index, frame.timestamp_sec, value, value >= threshold)
                          for frame, value in zip(frames, values, strict=True)]
                variants = {"frame_difference": scores, "confirm_2": confirm_frame_runs(scores, 2),
                            "confirm_3": confirm_frame_runs(scores, 3)}
                if scene == "avenue":
                    variants["avenue_autoencoder"] = autoencoder.score_frames(
                        tensors, [frame.timestamp_sec for frame in frames], [frame.frame_index for frame in frames],
                    )
                clip_results = details[Path(clip["path"]).name] = {}
                for name, flags in variants.items():
                    metrics = clip_results[name] = measure(flags, frames, clip)
                    for key, value in metrics.items():
                        results[name][key] += value
            report["scenes"][scene] = {
                "split_sha256": fingerprint(manifest_path),
                "normal_validation_clips": len(validation), "test_clips": len(tests),
                "labeled_events": sum(len(clip["windows"]) for clip in tests),
                "motion_threshold": threshold, "variants": dict(results), "by_clip": details,
            }
    out = Path("reports/False_Alert_Confirmation_Experiment.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for scene, findings in report["scenes"].items():
        print(scene, json.dumps(findings["variants"]), flush=True)


if __name__ == "__main__":
    evaluate()
