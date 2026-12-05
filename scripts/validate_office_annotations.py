"""Audit local annotation drafts, compare pretrained detectors and propose review intervals."""

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    keypointrcnn_resnet50_fpn,
    ssdlite320_mobilenet_v3_large,
)

from prepare_office_annotations import DATA, ROOT, WEIGHTS, compare, overlap, read, save


BASE = DATA / "annotation_benchmark"
OUTPUT = BASE / "validation"
SSD = DATA / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
POSE = DATA / "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
OPENCV_POSE = DATA / "pose_estimation_mediapipe_2023mar.onnx"
SCORE = 0.50


def load_model(builder, weights):
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith(weights.stem.rsplit("-", 1)[1]):
        raise ValueError(f"Checkpoint checksum mismatch: {weights.name}")
    model = builder(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return model.eval(), digest


def infer(model, image):
    tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255)
    started = perf_counter()
    with torch.inference_mode():
        output = model([tensor])[0]
    elapsed = perf_counter() - started
    accepted = torch.where((output["labels"] == 1) & (output["scores"] >= .05))[0].tolist()
    boxes = []
    for index in accepted:
        box = {"bbox_xyxy": output["boxes"][index].tolist(), "score": float(output["scores"][index])}
        if "keypoints" in output:
            box["keypoints"] = output["keypoints"][index].tolist()
            box["keypoint_scores"] = output["keypoints_scores"][index].tolist()
        boxes.append(box)
    return boxes, elapsed


def at_score(boxes, threshold=SCORE):
    return [item for item in boxes if item["score"] >= threshold]


def pair(left, right, minimum=.5):
    scores = overlap(left, right)
    candidates = sorted(((float(scores[i, j]), i, j) for i in range(len(left))
                         for j in range(len(right)) if scores[i, j] >= minimum), reverse=True)
    used_left, used_right = set(), set()
    for score, i, j in candidates:
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
            yield i, j, score


def box_valid(box, width, height):
    x1, y1, x2, y2 = box
    return all(math.isfinite(x) for x in box) and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def audit(frames):
    findings, tracks = [], defaultdict(list)
    for frame in frames:
        width, height = frame["width"], frame["height"]
        checks = []
        track_counts = Counter(box["track_id"] for box in frame["boxes"])
        for index, box in enumerate(frame["boxes"]):
            if not box_valid(box["bbox_xyxy"], width, height):
                checks.append(f"invalid_box:{index}")
                continue
            if not 0 <= box["score"] <= 1:
                checks.append(f"invalid_score:{index}")
            elif box["score"] < .65:
                checks.append(f"low_score:{index}")
            tracks[(frame["recording_id"], box["track_id"])].append((frame["time_sec"], box))
        valid_boxes = [box for box in frame["boxes"] if box_valid(box["bbox_xyxy"], width, height)]
        scores = overlap(valid_boxes, valid_boxes)
        for i in range(len(valid_boxes)):
            for j in range(i + 1, len(valid_boxes)):
                if scores[i, j] >= .85:
                    checks.append(f"possible_duplicate:{valid_boxes[i]['track_id']}:{valid_boxes[j]['track_id']}")
        checks.extend(f"repeated_track:{track}" for track, count in track_counts.items() if count > 1)
        if checks:
            findings.append({"frame": frame["filename"], "issues": checks})
    continuity = []
    for (recording, track), items in tracks.items():
        items.sort(key=lambda item: item[0])
        for (first, a), (second, b) in zip(items, items[1:]):
            iou = float(overlap([a], [b])[0, 0])
            if not 0 < second - first <= .201 or iou < .45:
                continuity.append({"recording_id": recording, "track_id": track, "start_sec": first,
                                   "end_sec": second, "iou": iou})
    return findings, continuity


def grade(rows):
    tp = unmatched = missed = 0
    for predictions, references in rows:
        hit, extra, miss = compare(predictions, references)
        tp += hit
        unmatched += extra
        missed += miss
    return {"matched": tp, "unmatched_predictions": unmatched, "missed_reference": missed,
            "precision": tp / (tp + unmatched) if tp + unmatched else None,
            "recall": tp / (tp + missed) if tp + missed else None,
            "f1": 2 * tp / (2 * tp + unmatched + missed) if tp + unmatched + missed else None}


def pose_features(box):
    joints = np.array(box["keypoints"])[:, :2]
    scores = np.array(box["keypoint_scores"])
    _, top, _, bottom = box["bbox_xyxy"]
    height = bottom - top
    if height < 40:
        return None
    features = []
    for shoulder, hip, knee, ankle in ((5, 11, 13, 15), (6, 12, 14, 16)):
        if min(scores[[shoulder, hip, knee, ankle]]) < box.get("joint_score_floor", 1):
            continue
        upper = joints[hip] - joints[knee]
        lower = joints[ankle] - joints[knee]
        denominator = np.linalg.norm(upper) * np.linalg.norm(lower)
        if denominator <= 1 or joints[hip, 1] - joints[shoulder, 1] < .1 * height:
            continue
        angle = math.degrees(math.acos(np.clip(np.dot(upper, lower) / denominator, -1, 1)))
        thigh_drop = (joints[knee, 1] - joints[hip, 1]) / height
        ankle_offset = (joints[ankle] - joints[hip]) / height
        features.append((angle, thigh_drop, ankle_offset))
    if not features:
        return None
    center = joints[[11, 12]].mean(axis=0)
    return {"knee_angle": float(median(item[0] for item in features)),
            "thigh_drop": float(median(item[1] for item in features)),
            "ankle_offset": np.mean([item[2] for item in features], axis=0), "center": center,
            "height": height}


def boxed_pose(net, image, box):
    """Run OpenCV Zoo's pose model on a padded, upright person crop."""
    x1, y1, x2, y2 = box["bbox_xyxy"]
    side = max(x2 - x1, y2 - y1) * 1.25
    x, y = (x1 + x2 - side) / 2, (y1 + y2 - side) / 2
    scale = 256 / side
    transform = np.array([[scale, 0, -x * scale], [0, scale, -y * scale]], dtype=np.float32)
    crop = cv2.warpAffine(image, transform, (256, 256))
    tensor = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255
    net.setInput(tensor)
    outputs = net.forward(net.getUnconnectedOutLayersNames())
    score = float(next(value for value in outputs if value.size == 1).item())
    if score < .6:
        return None
    joints = next(value for value in outputs if value.size == 195).reshape(39, 5)
    coco = np.zeros((17, 3), dtype=np.float32)
    visibility = np.zeros(17, dtype=np.float32)
    for target, source in ((5, 11), (6, 12), (11, 23), (12, 24), (13, 25),
                           (14, 26), (15, 27), (16, 28)):
        point = joints[source]
        coco[target, :2] = (x + point[0] / scale, y + point[1] / scale)
        xx, yy = coco[target, :2]
        if 0 <= xx < image.shape[1] and 0 <= yy < image.shape[0]:
            visibility[target] = 1 / (1 + math.exp(-float(np.clip(min(point[3:]), -40, 40))))
    return {**box, "keypoints": coco.tolist(), "keypoint_scores": visibility.tolist(),
            "joint_score_floor": .55, "pose_score": score}


def provisional(observations):
    tracks = defaultdict(list)
    for frame, track, box in observations:
        tracks[(frame["recording_id"], track)].append((frame["time_sec"], pose_features(box)))
    intervals, transitions = [], []
    for (recording, track), rows in tracks.items():
        rows.sort(key=lambda row: row[0])
        previous = None
        window = []
        for timestamp, features in rows:
            if features is None or (window and timestamp - window[-1][0] > .201):
                window = []
            if features is None:
                previous = None
                continue
            window = [(t, pose) for t, pose in window if timestamp - t <= .81]
            window.append((timestamp, features))
            if len(window) < 3:
                continue
            poses = [item[1] for item in window]
            scale = median(pose["height"] for pose in poses)
            translation = np.linalg.norm(poses[-1]["center"] - poses[0]["center"]) / scale
            ankle_variation = np.linalg.norm(np.ptp([pose["ankle_offset"] for pose in poses], axis=0))
            angle = median(pose["knee_angle"] for pose in poses)
            thigh = median(pose["thigh_drop"] for pose in poses)
            if 60 <= angle <= 125 and abs(thigh) <= .15 and translation <= .13:
                label = "sitting"
            elif angle >= 150 and thigh >= .13 and translation <= .065 and ankle_variation <= .10:
                label = "standing"
            elif angle >= 120 and thigh >= .10 and translation >= .15 and ankle_variation >= .10:
                label = "walking"
            else:
                if previous:
                    transitions.append({"recording_id": recording, "track_id": track,
                                        "time_sec": timestamp, "from": previous["activity"],
                                        "to": "uncertain", "reason": "pose or motion changed"})
                previous = None
                continue
            if previous and previous["activity"] == label and timestamp - previous["end_sec"] <= .201:
                previous["end_sec"] = timestamp
                previous["supporting_windows"] += 1
                continue
            if previous:
                transitions.append({"recording_id": recording, "track_id": track, "time_sec": timestamp,
                                    "from": previous["activity"], "to": label})
            previous = {"recording_id": recording, "track_id": track, "activity": label,
                        "start_sec": timestamp, "end_sec": timestamp, "evidence_start_sec": window[0][0],
                        "supporting_windows": 1, "review_status": "pending_human_review"}
            intervals.append(previous)
    return [item for item in intervals if item["supporting_windows"] >= 2], transitions


def source_intervals():
    retained = {item["path"]: item["sha256"] for item in read(DATA / "usable_manifest.json")["entries"]}
    source = read(ROOT / "data/raw/workplace_public/gmdcsa24/manifest.json")
    usable, flagged = [], []
    for record in source["entries"]:
        if retained.get(record["path"]) != record["sha256"]:
            continue
        for event in record["events"]:
            activity = event["label"].lower()
            if activity not in {"walking", "sitting", "standing"}:
                continue
            item = {"path": record["path"], "subject": record["subject"], "source_split": record["split"],
                    "annotation_file": record["annotation"], "activity": activity,
                    "original_label": event["label"], "start_sec": event["start_sec"],
                    "end_sec": event["end_sec"], "track_id": None, "provenance": "dataset_provided"}
            if record["source_timing_needs_review"] or not 0 <= item["start_sec"] < item["end_sec"] <= record["duration_sec"]:
                flagged.append(item)
            else:
                usable.append(item)
    return {"source": source["source"], "license": source["license"], "domain": "staged home recordings",
            "in_range_intervals": usable, "time_review_required": flagged}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true", help="Check the baseline without alternative weights")
    mode.add_argument("--opencv-pose", action="store_true", help="Use the local OpenCV pose model on pilot boxes")
    mode.add_argument("--torch-pose", action="store_true", help="Include Keypoint R-CNN when its checkpoint is available")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    benchmark = read(BASE / "person_benchmark.json")["frames"]
    pilot = read(BASE / "person_drafts_pending.json")["frames"]
    audits, continuity = audit(pilot)
    save(OUTPUT, "quality_checks.json", {"frame_findings": audits, "track_findings": continuity})
    reference_rows = defaultdict(list)
    diagnostics, timings, agreement_pilot, pose_observations = [], defaultdict(list), [], []
    models = [
        ("faster_rcnn_mobilenet", fasterrcnn_mobilenet_v3_large_320_fpn, WEIGHTS),
        ("ssdlite_mobilenet", ssdlite320_mobilenet_v3_large, SSD),
        ("keypoint_rcnn_resnet50", keypointrcnn_resnet50_fpn, POSE),
    ]
    if args.baseline_only:
        models = models[:1]
    elif not args.torch_pose:
        models = models[:2]
    hashes = {}
    for name, builder, weights in models:
        model, hashes[name] = load_model(builder, weights)
        infer(model, cv2.imread(str(ROOT / benchmark[0]["path"])))
        for frame in benchmark:
            image = cv2.imread(str(ROOT / frame["path"]))
            predictions, elapsed = infer(model, image)
            timings[name].append(elapsed)
            frame.setdefault("model_outputs", {})[name] = predictions
            reference = [box for box in frame["boxes"] if box["entity"] == "person"]
            for threshold in (.15, .30, .50):
                row = (at_score(predictions, threshold), reference)
                reference_rows[name, threshold, frame["recording_id"]].append(row)
                reference_rows[name, threshold, "all"].append(row)
            if name == "faster_rcnn_mobilenet":
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                adjusted, _ = infer(model, cv2.convertScaleAbs(image, alpha=.85, beta=18))
                best_ious = (overlap(reference, at_score(predictions)).amax(dim=1).tolist()
                             if reference and at_score(predictions) else [0] * len(reference))
                diagnostics.append({"path": frame["path"], "resolution": [gray.shape[1], gray.shape[0]],
                                    "luma_mean": round(float(gray.mean()), 2),
                                    "luma_std": round(float(gray.std()), 2),
                                    "bright_pixels_fraction": float(np.mean(gray >= 245)),
                                    "best_iou_at_050_per_box": best_ious,
                                    "matched_after_brightness_probe": compare(at_score(adjusted), reference)[0],
                                    "matched_before_brightness_probe": compare(at_score(predictions), reference)[0]})
        if name != "faster_rcnn_mobilenet":
            for frame in pilot:
                image = cv2.imread(str(BASE / "pilot_frames" / frame["filename"]))
                predictions, _ = infer(model, image)
                boxes = at_score(predictions)
                matches = list(pair(frame["boxes"], boxes))
                agreement_pilot.append({"filename": frame["filename"], "model": name,
                                        "model_boxes": boxes, "matches": matches,
                                        "baseline_only": [i for i in range(len(frame["boxes"]))
                                                          if i not in {m[0] for m in matches}],
                                        "alternative_only": [i for i in range(len(boxes))
                                                             if i not in {m[1] for m in matches}]})
                if name == "keypoint_rcnn_resnet50":
                    for i, j, _ in matches:
                        pose_observations.append((frame, frame["boxes"][i]["track_id"], boxes[j]))
        del model
    if args.opencv_pose:
        with OPENCV_POSE.open("rb") as stream:
            hashes["opencv_mediapipe_pose"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if hashes["opencv_mediapipe_pose"] != "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f":
            raise ValueError("OpenCV Zoo pose checkpoint checksum mismatch")
        net = cv2.dnn.readNet(str(OPENCV_POSE))
        for frame in pilot:
            image = cv2.imread(str(BASE / "pilot_frames" / frame["filename"]))
            for box in frame["boxes"]:
                pose = boxed_pose(net, image, box)
                if pose is not None:
                    pose_observations.append((frame, box["track_id"], pose))
    metrics = [{"model": model, "score": threshold, "group": group, **grade(rows)}
               for (model, threshold, group), rows in reference_rows.items()]
    activity_intervals, transitions = provisional(pose_observations)
    save(OUTPUT, "reused_source_intervals.json", source_intervals())
    review_queue = []
    for frame in benchmark:
        ref = [box for box in frame["boxes"] if box["entity"] == "person"]
        predictions = at_score(frame["model_outputs"]["faster_rcnn_mobilenet"])
        pairs = list(pair(ref, predictions))
        if len(pairs) < max(len(ref), len(predictions)):
            review_queue.append({"priority": "high", "type": "reference_prediction_disagreement",
                                 "frame": frame["path"], "matched": len(pairs),
                                 "reference_boxes": len(ref), "predictions": len(predictions)})
    models_by_review_frame = defaultdict(list)
    for item in agreement_pilot:
        if item["baseline_only"] or item["alternative_only"]:
            models_by_review_frame[item["filename"]].append(item["model"])
    for filename, alternatives in models_by_review_frame.items():
        review_queue.append({"priority": "high", "type": "detector_disagreement",
                             "frame": filename, "models": alternatives})
    for item in audits:
        review_queue.append({"priority": "high", "type": "box_quality", **item})
    for item in continuity:
        review_queue.append({"priority": "high", "type": "track_continuity", **item})
    for item in transitions:
        review_queue.append({"priority": "high", "type": "activity_transition", **item})
    draft_activities = {item["activity"] for item in activity_intervals}
    for frame in read(BASE / "pilot_reference_pending.json")["frames"]:
        if frame["source_id"] != "office":
            continue
        for activity in sorted({box["activity"].lower() for box in frame["annotations"]} - draft_activities):
            review_queue.append({"priority": "high", "type": "pending_activity_reference",
                                 "frame": frame["filename"], "activity": activity,
                                 "time_sec": frame["time_sec"]})
    for index, frame in enumerate(pilot):
        if agreement_pilot and index % 7 == 0 and frame["filename"] not in models_by_review_frame:
            review_queue.append({"priority": "sample", "type": "concordant_frame_sample",
                                 "frame": frame["filename"]})
    save(OUTPUT, "comparison.json", {"weights_sha256": hashes, "metrics": metrics,
         "mean_cpu_ms": {name: 1000 * sum(values) / len(values) for name, values in timings.items()},
         "diagnostics": diagnostics, "evaluation_frames": benchmark, "pilot_agreement": agreement_pilot,
         "split_policy": "The 35 Edinburgh frames are diagnostic only after comparison. Keep all their source footage out of training and reserve new sessions for final testing."})
    save(OUTPUT, "pending_review.json", {"draft_activity_intervals": activity_intervals,
         "pose_observations": len(pose_observations),
         "pose_observations_with_usable_joints": sum(pose_features(box) is not None for _, _, box in pose_observations),
         "pose_model": "OpenCV Zoo MediaPipe on detector crops" if args.opencv_pose else
         "Keypoint R-CNN" if "keypoint_rcnn_resnet50" in hashes else None,
         "verified_activity_intervals": 0,
         "transitions": transitions, "priority_queue": review_queue,
         "handling": "Review priority cases first. Sample concordant boxes for defects shared by the detectors. Human confirmation remains separate."})
    print({"metrics_050": [row for row in metrics if row["score"] == .50], "pose_matches": len(pose_observations),
           "interval_counts": dict(Counter(item["activity"] for item in activity_intervals)),
           "track_flags": len(continuity), "priority_queue": len(review_queue)})


if __name__ == "__main__":
    main()
