"""Evaluate the saved fall baseline over complete videos at a fixed threshold."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from backend.src.engine.preprocessing.frame_extractor import FrameExtractor
from backend.src.engine.training.train_fall_v2 import score
from backend.src.engine.training.train_ur_fall_pilot import motion_features


ROOT = Path("data/raw/workplace_public/imvia_fall")
OFFICE = Path("data/raw/workplace_samples/video_sample1")
CHECKPOINT = Path("experiments/checkpoints/workplace_fall_baseline.pt")
REPORT = Path("reports/Continuous_Fall_Evaluation.json")
WINDOW_FRAMES = 10
STRIDE = 2
MIN_POSITIVE_WINDOWS = 2


def detect(frames, model, offset, scale, threshold):
    starts = list(range(0, len(frames) - WINDOW_FRAMES + 1, STRIDE))
    last_start = len(frames) - WINDOW_FRAMES
    if starts and starts[-1] != last_start:
        starts.append(last_start)
    data = [motion_features([f.image_rgb for f in frames[i:i + WINDOW_FRAMES]]) for i in starts]
    scores = score(data, model, offset, scale) if data else []
    events = []
    run = []
    for index, value in enumerate([*scores, -1]):
        if value >= threshold:
            run.append(index)
            continue
        if len(run) >= MIN_POSITIVE_WINDOWS:
            peak = max(run, key=scores.__getitem__)
            events.append({
                "start_sec": frames[starts[run[0]]].timestamp_sec,
                "end_sec": frames[starts[run[-1]] + WINDOW_FRAMES - 1].timestamp_sec,
                "first_alert_sec": frames[starts[run[MIN_POSITIVE_WINDOWS - 1]] + WINDOW_FRAMES - 1].timestamp_sec,
                "peak_score": scores[peak],
            })
        run = []
    return events, len(scores), max(scores, default=None)


def overlaps(a, b):
    return a["start_sec"] < b["end_sec"] and b["start_sec"] < a["end_sec"]


def run():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    threshold = checkpoint["threshold"]
    model = nn.Linear(len(checkpoint["features"]), 1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    extractor = FrameExtractor(target_fps=10, frame_size=(128, 128))
    manifest_bytes = (ROOT / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != checkpoint["imvia_manifest_sha256"]:
        raise ValueError("The evaluation manifest differs from the checkpoint manifest.")
    rows = []

    def analyze(path, group, source_path, expected_digest):
        with source_path.open("rb") as video:
            if hashlib.file_digest(video, "sha256").hexdigest() != expected_digest:
                raise ValueError(f"Changed source clip: {source_path}")
        started = perf_counter()
        frames = extractor.extract_from_file(str(path))
        events, window_count, peak = detect(
            frames, model, checkpoint["feature_offset"], checkpoint["feature_scale"], threshold,
        )
        result = {
            "video": source_path.as_posix(), "group": group,
            "last_sample_sec": frames[-1].timestamp_sec if frames else None,
            "scored_windows": window_count, "peak_score": peak, "alerts": events,
            "processing_seconds": round(perf_counter() - started, 3),
        }
        if not window_count:
            raise ValueError(f"Too few readable frames: {path}")
        rows.append(result)
        return result

    for row in json.loads(manifest_bytes)["entries"]:
        if row["scene"] != "Home_01":
            continue
        path = Path(row["video"])
        decoded = Path("data/processed/imvia_fall/Home_01") / path.with_suffix(".mp4").name
        result = analyze(decoded, "annotated_staged_test", path, row["sha256"])
        annotation = {"start_sec": row["start_frame"] / 25, "end_sec": row["end_frame"] / 25}
        matching = [event for event in result["alerts"] if overlaps(event, annotation)]
        result.update({
            "ground_truth": annotation, "matched_falls": int(bool(matching)),
            "false_alerts": len(result["alerts"]) - int(bool(matching)),
            "missed_falls": int(not matching),
        })

    review = json.loads((ROOT.parent / "ur_fall/review_labels.json").read_text(encoding="utf-8"))["labels"]
    for row in json.loads((OFFICE / "weak_labels.json").read_text(encoding="utf-8"))["clips"]:
        if row["annotation"]["role"] == "excluded":
            continue
        path = OFFICE / row["file"]
        result = analyze(path, "office_exploratory", path, row["sha256"])
        labels = [label for label in review if label["sha256"] == row["sha256"]]
        for event in result["alerts"]:
            event["provisional_activity_overlaps"] = [
                {key: label[key] for key in ("start_sec", "end_sec", "activity", "status")}
                for label in labels if overlaps(event, label)
            ]

    verified = [row for row in rows if row["group"] == "annotated_staged_test"]
    tp, fp, fn = (sum(row[key] for row in verified) for key in ("matched_falls", "false_alerts", "missed_falls"))
    report = {
        "checkpoint": CHECKPOINT.as_posix(), "threshold": threshold, "sample_fps": 10,
        "window_frames": WINDOW_FRAMES, "stride_frames": STRIDE,
        "minimum_consecutive_positive_windows": MIN_POSITIVE_WINDOWS,
        "matching": "One alert with positive temporal overlap per fall; additional alerts count as false alerts.",
        "staged_test": {
            "true_positives": tp, "false_alerts": fp, "missed_falls": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        },
        "office_note": "Unverified activity labels. Office alerts are candidates only.",
        "videos": rows,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {REPORT}")


if __name__ == "__main__":
    run()
