"""Train a research-only clip classifier on the collected UR Fall pilot subset."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from backend.src.engine.preprocessing.video_preprocessor import VideoPreprocessor

DATA = Path("data/raw/workplace_public/ur_fall/video_manifest.json")
CHECKPOINT = Path("experiments/checkpoints/ur_fall_pilot.pt")
REPORT = Path("experiments/results/ur_fall_pilot.json")
LABELS = {"daily_activity": 0, "staged_fall": 1}
TEST_CLIPS = {"fall-03-cam0.mp4", "adl-03-cam0.mp4"}
FEATURES = (
    "motion_mean", "motion_p90", "motion_max", "vertical_shift_mean",
    "vertical_shift_p90", "lower_motion_share_mean", "lower_motion_share_p90",
)


def extract_features(path, preprocessor):
    _, frames, _ = preprocessor.process_video(str(path))
    return motion_features([frame.image_rgb for frame in frames])


def motion_features(rgb_frames):
    if len(rgb_frames) < 3:
        raise ValueError("Too few sampled frames")
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb_frames]).astype(np.float32)
    difference = np.abs(np.diff(gray, axis=0)) / 255.0
    weights = difference.sum(axis=(1, 2))
    centers = (difference.sum(axis=2) * np.linspace(0, 1, gray.shape[1])).sum(axis=1)
    centers = np.divide(centers, weights, out=np.full_like(centers, 0.5), where=weights > 0)
    shift = np.maximum(np.diff(centers), 0)
    lower = difference[:, gray.shape[1] // 2:, :].sum(axis=(1, 2))
    lower_share = np.divide(lower, weights, out=np.zeros_like(weights), where=weights > 0)
    motion = difference.mean(axis=(1, 2))
    return [motion.mean(), np.percentile(motion, 90), motion.max(),
            shift.mean(), np.percentile(shift, 90), lower_share.mean(), np.percentile(lower_share, 90)]


def train(manifest_path=DATA, *, office_labels=None):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    preprocessor = VideoPreprocessor(target_fps=10, frame_size=(128, 128))
    train_rows, test_rows = [], []
    seen = set()
    for entry in manifest["entries"]:
        path = manifest_path.parent / entry["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"] or digest in seen:
            raise ValueError(f"Changed or duplicate input video: {path}")
        seen.add(digest)
        row = (entry["file"], LABELS[entry["label"]], extract_features(path, preprocessor))
        (test_rows if path.name in TEST_CLIPS else train_rows).append(row)
    if len(train_rows) != 4 or {row[0] for row in test_rows} != TEST_CLIPS:
        raise ValueError("Expected the fixed four-training-clip and two-test-clip pilot split.")
    if sum(row[1] for row in train_rows) != 2 or sum(row[1] for row in test_rows) != 1:
        raise ValueError("Both splits must have balanced labels.")

    weights = [1.0] * len(train_rows)
    auxiliary = []
    office_digest = None
    if office_labels:
        office_bytes = office_labels.read_bytes()
        office_digest = hashlib.sha256(office_bytes).hexdigest()
        for entry in json.loads(office_bytes)["clips"]:
            annotation = entry["annotation"]
            if annotation["role"] == "excluded":
                continue
            if annotation["weak_label"] != "no_visible_fall":
                raise ValueError("Expected a reviewed weak negative.")
            path = office_labels.parent / entry["file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"] or digest in seen:
                raise ValueError(f"Changed or duplicate input video: {path}")
            seen.add(digest)
            row = (entry["file"], 0, extract_features(path, preprocessor))
            if annotation["role"] == "weak_training_negative":
                train_rows.append(row)
                weights.append(0.5)
            else:
                auxiliary.append(row)

    train_x = torch.tensor([row[2] for row in train_rows], dtype=torch.float32)
    train_y = torch.tensor([row[1] for row in train_rows], dtype=torch.float32)
    sample_weights = torch.tensor(weights, dtype=torch.float32)
    offset = (train_x * sample_weights[:, None]).sum(dim=0) / sample_weights.sum()
    variance = ((train_x - offset).square() * sample_weights[:, None]).sum(dim=0) / sample_weights.sum()
    scale = variance.sqrt().clamp_min(1e-6)
    train_x = (train_x - offset) / scale
    torch.manual_seed(42)
    model = nn.Linear(len(FEATURES), 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.1)
    loss = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(100):
        optimizer.zero_grad()
        objective = (loss(model(train_x).flatten(), train_y) * sample_weights).sum() / sample_weights.sum()
        objective.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_x = torch.tensor([row[2] for row in test_rows], dtype=torch.float32)
        scores = model((test_x - offset) / scale).sigmoid().flatten().tolist()
    predictions = [{"file": row[0], "actual": row[1], "predicted": int(score >= 0.5), "fall_score": score}
                   for row, score in zip(test_rows, scores, strict=True)]
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    office_check = []
    if auxiliary:
        with torch.no_grad():
            features = torch.tensor([row[2] for row in auxiliary], dtype=torch.float32)
            scores = model((features - offset) / scale).sigmoid().flatten().tolist()
        office_check = [{"file": row[0], "weak_label": "no_visible_fall", "fall_score": score,
                         "predicted": int(score >= 0.5)} for row, score in zip(auxiliary, scores, strict=True)]
    checkpoint = CHECKPOINT.with_name("ur_fall_office_pilot.pt") if office_labels else CHECKPOINT
    report_path = REPORT.with_name("ur_fall_office_pilot.json") if office_labels else REPORT
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "feature_offset": offset, "feature_scale": scale,
                "features": FEATURES, "sample_fps": 10, "frame_size": (128, 128), "threshold": 0.5,
                "labels": LABELS, "manifest_sha256": manifest_digest, "office_labels_sha256": office_digest}, checkpoint)
    report = {"model": "PyTorch linear classifier on temporal motion features", "epochs": 100,
              "scope": "Non-commercial academic pilot. Clip-level labels, no event timestamps. Subject independence unverified.",
              "source": manifest["source"], "license": manifest["license"], "manifest_sha256": manifest_digest,
              "checkpoint": checkpoint.as_posix(), "labels": LABELS, "features": FEATURES, "threshold": 0.5,
              "training_clips": [row[0] for row in train_rows], "training_weights": weights,
              "office_labels_sha256": office_digest, "office_exploratory_check": office_check,
              "test_predictions": predictions,
              "test_correct": sum(p["actual"] == p["predicted"] for p in predictions),
              "test_count": len(predictions)}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA)
    parser.add_argument("--office-labels", type=Path)
    args = parser.parse_args()
    train(args.manifest, office_labels=args.office_labels)
