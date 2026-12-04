"""Train and compare the revised research fall pilot on video-disjoint splits."""
import hashlib
import json
from pathlib import Path

import cv2
import torch
from torch import nn

from backend.src.engine.preprocessing.frame_extractor import FrameExtractor
from backend.src.engine.training.train_ur_fall_pilot import FEATURES, LABELS, motion_features

ROOT = Path("data/raw/workplace_public/ur_fall")
OUTPUT = Path("experiments/results/fall_pilot_v2_comparison.json")
CHECKPOINT = Path("experiments/checkpoints/ur_fall_v2.pt")
ORIGINAL = Path("experiments/checkpoints/ur_fall_pilot.pt")


def features(path, *, crop=False, start=0, end=float("inf")):
    frames = FrameExtractor(target_fps=10, frame_size=(128, 128))
    if crop:
        # UR published demo videos show depth on the left and RGB on the right.
        frames = FrameExtractor(target_fps=10, frame_size=(128, 256))
    images = []
    for frame in frames.stream_from_file(str(path)):
        if frame.timestamp_sec >= end:
            break
        if frame.timestamp_sec >= start:
            image = frame.image_rgb[:, 128:] if crop else frame.image_rgb
            images.append(image)
    return motion_features(images)


def statistics(truth, scores, threshold):
    predicted = [int(score >= threshold) for score in scores]
    tp = sum(p == y == 1 for p, y in zip(predicted, truth, strict=True))
    fp = sum(p == 1 and y == 0 for p, y in zip(predicted, truth, strict=True))
    fn = sum(p == 0 and y == 1 for p, y in zip(predicted, truth, strict=True))
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "false_positives": fp, "false_negatives": fn, "true_positives": tp,
        "predicted": predicted, "scores": scores, "threshold": threshold,
    }


def score(data, model, offset, scale):
    with torch.no_grad():
        return model((torch.tensor(data, dtype=torch.float32) - offset) / scale).sigmoid().flatten().tolist()


def run():
    split_path = ROOT / "v2_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    seen = set()
    groups = {"train": [], "validation": [], "test": []}
    for item in split["entries"]:
        path = Path(item["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["sha256"] or digest in seen:
            raise ValueError(f"Changed or duplicate video: {path}")
        seen.add(digest)
        groups[item["split"]].append((path, LABELS[item["label"]], features(path, crop=True)))
    if tuple(map(len, groups.values())) != (8, 2, 4) or any({r[1] for r in rows} != {0, 1} for rows in groups.values()):
        raise ValueError("Expected the fixed balanced 8/2/4 split.")

    train_x = torch.tensor([row[2] for row in groups["train"]], dtype=torch.float32)
    train_y = torch.tensor([row[1] for row in groups["train"]], dtype=torch.float32)
    offset, scale = train_x.mean(0), train_x.std(0, unbiased=False).clamp_min(1e-6)
    torch.manual_seed(42)
    model = nn.Linear(len(FEATURES), 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.03, weight_decay=.1)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(100):
        optimizer.zero_grad()
        loss(model((train_x - offset) / scale).flatten(), train_y).backward()
        optimizer.step()
    validation = groups["validation"]
    valid_y = [r[1] for r in validation]
    valid_scores = score([r[2] for r in validation], model, offset, scale)
    candidates = (0.3, 0.4, 0.5, 0.6, 0.7)
    threshold = max(candidates, key=lambda t: (statistics(valid_y, valid_scores, t)["f1"] or 0, -abs(t-.5), t))

    old = torch.load(ORIGINAL, map_location="cpu", weights_only=True)
    baseline = nn.Linear(len(FEATURES), 1)
    baseline.load_state_dict(old["model_state_dict"])
    assess_original = lambda rows: score(rows, baseline, old["feature_offset"], old["feature_scale"])
    test = groups["test"]
    truth = [r[1] for r in test]
    comparison = {
        "original": statistics(truth, assess_original([features(r[0]) for r in test]), old["threshold"]),
        "updated": statistics(truth, score([r[2] for r in test], model, offset, scale), threshold),
    }

    office_rows = []
    for item in json.loads((ROOT / "review_labels.json").read_text(encoding="utf-8"))["labels"]:
        if item["split"] != "workplace_review":
            continue
        path = Path(item["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"] or item["sha256"] in seen:
            raise ValueError(f"Invalid independent office footage: {path}")
        row = features(path, start=item["start_sec"], end=item["end_sec"])
        former = assess_original([row])[0]
        updated = score([row], model, offset, scale)[0]
        office_rows.append({"clip": path.name, "activity": item["activity"], "start_sec": item["start_sec"],
                            "end_sec": item["end_sec"], "label_status": item["status"],
                            "original_score": former, "updated_score": updated,
                            "original_alert": former >= old["threshold"], "updated_alert": updated >= threshold})

    digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
    torch.save({"model_state_dict": model.state_dict(), "features": FEATURES, "feature_offset": offset,
                "feature_scale": scale, "threshold": threshold, "sample_fps": 10,
                "frame_size": (128, 128), "training_layout": "RGB panel only",
                "split_sha256": digest}, CHECKPOINT)
    report = {
        "split_sha256": digest, "split": {k: [r[0].name for r in v] for k, v in groups.items()},
        "validation_threshold_candidates": candidates, "validation": statistics(valid_y, valid_scores, threshold),
        "test_actual": truth, "comparison": comparison, "office_provisional_segments": office_rows,
        "office_candidate_alerts": {key: sum(row[key+"_alert"] for row in office_rows) for key in ("original", "updated")},
        "limitations": ["Disjoint videos; subject independence unverified.",
                        "Original consumes the whole UR composite; updated uses the RGB panel only.",
                        "Office segment labels are provisional. No verified workplace positive or kneeling case."],
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
