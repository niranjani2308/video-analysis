"""Offline, track-level office activity pilot with no application integration."""

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.video import MC3_18_Weights, mc3_18

from prepare_office_annotations import DATA, ROOT, WEIGHTS, read, save
from validate_office_annotations import (
    OPENCV_POSE, at_score, boxed_pose, box_valid, infer, load_model, pair, pose_features,
    source_intervals,
)


RATE = 8
CLASSES = ("walking", "sitting", "standing", "sitting_down", "standing_up")
UNKNOWN = "unknown"
VIDEO_WEIGHTS = DATA / "mc3_18-a90a0ba3.pth"
OUTPUT = DATA / "activity_recognition_pilot"

BOX_RULES = {
    "fully_visible": "Use a tight rectangle around the person's complete visible silhouette. Include their visible limbs and feet. Exclude carried objects and seated furniture.",
    "partially_visible": "Enclose only visible body pixels, clip at the image boundary, and flag truncation or occlusion. Never extend a rectangle into an unseen body region.",
    "ambiguous": "Leave ambiguous person-shaped regions pending or ignored. Do not train on unreviewed negatives around them.",
    "continuity": "Keep anonymous IDs within each recording. Provisional matching links consecutive overlapping boxes and starts a new track after a missed observation; review identity at crossings.",
    "coordinates": "Pixel xyxy with left/top inclusive and right/bottom exclusive.",
    "reference_policy": "Preserve publisher coordinates and native conventions separately.",
}


def decode(path, limit_sec=None):
    cap = cv2.VideoCapture(str(ROOT / path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid video FPS for {path}")
    frames = []
    try:
        while limit_sec is None or len(frames) / fps < limit_sec:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No decoded frames for {path}")
    return frames, fps


def observations(detector, pose_net, frames, fps):
    previous, serial = [], 0
    tracks = defaultdict(list)
    for frame_index in sorted({round(t * fps / RATE) for t in range(math.ceil(len(frames) * RATE / fps))}):
        if frame_index >= len(frames):
            continue
        image = frames[frame_index]
        height, width = image.shape[:2]
        predictions, _ = infer(detector, image)
        boxes = [box for box in at_score(predictions) if box_valid(box["bbox_xyxy"], width, height)]
        matches = {j: previous[i]["track_id"] for i, j, _ in pair(previous, boxes, .35)}
        for index, box in enumerate(boxes):
            if index not in matches:
                serial += 1
            track_id = matches.get(index, f"person-{serial:04d}")
            pose = boxed_pose(pose_net, image, box)
            feature = pose_features(pose) if pose is not None else None
            if feature is not None:
                feature = {key: value.tolist() if isinstance(value, np.ndarray) else value
                           for key, value in feature.items()}
            x1, y1, x2, y2 = box["bbox_xyxy"]
            box.update(track_id=track_id, frame_index=frame_index, time_sec=round(frame_index / fps, 6),
                       edge_truncation_candidate=min(x1, y1, width-x2, height-y2) < 2,
                       occlusion="unverified", pose_score=pose["pose_score"] if pose else None,
                       pose_features=feature)
            tracks[track_id].append(box)
        previous = boxes
    return tracks


def states(track, interval_limit):
    labels = [UNKNOWN] * len(track)
    for index in range(1, len(track) - 1):
        window = track[max(0, index - 2):index + 3]
        features = [item["pose_features"] for item in window]
        if any(pose is None for pose in features) or len(features) < 3:
            continue
        if any(b["time_sec"] - a["time_sec"] > interval_limit for a, b in zip(window, window[1:])):
            continue
        scale = median(pose["height"] for pose in features)
        translation = np.linalg.norm(np.subtract(features[-1]["center"], features[0]["center"])) / scale
        ankle_motion = np.linalg.norm(np.ptp([pose["ankle_offset"] for pose in features], axis=0))
        knee = median(pose["knee_angle"] for pose in features)
        thigh = median(pose["thigh_drop"] for pose in features)
        if 60 <= knee <= 125 and abs(thigh) <= .15 and translation <= .13:
            labels[index] = "sitting"
        elif knee >= 150 and thigh >= .13 and translation <= .065 and ankle_motion <= .10:
            labels[index] = "standing"
        elif knee >= 120 and thigh >= .10 and translation >= .15 and ankle_motion >= .10:
            labels[index] = "walking"
    for start in range(1, len(labels) - 1):
        old = labels[start - 1]
        if labels[start] != UNKNOWN or old not in {"sitting", "standing"}:
            continue
        end = start
        while end < len(labels) and labels[end] == UNKNOWN:
            end += 1
        if end >= len(labels) or {old, labels[end]} != {"sitting", "standing"}:
            continue
        before, after = track[start - 1], track[end]
        duration = after["time_sec"] - before["time_sec"]
        bridge = track[start-1:end+1]
        if not .25 <= duration <= 2 or any(row["pose_features"] is None for row in bridge):
            continue
        if any(b["time_sec"] - a["time_sec"] > interval_limit for a, b in zip(bridge, bridge[1:])):
            continue
        first, last = before["pose_features"], after["pose_features"]
        direction = 1 if old == "standing" else -1
        scale = median(item["pose_features"]["height"] for item in bridge)
        hip_drop = (last["center"][1] - first["center"][1]) / scale
        if direction * hip_drop >= .1:
            labels[start:end] = ["sitting_down" if direction == 1 else "standing_up"] * (end-start)
    return labels


def segments(path, track_id, track, labels, gap):
    result = []
    offset = 0
    while offset < len(track):
        label = labels[offset]
        end = offset + 1
        while (end < len(track) and labels[end] == label and
               track[end]["time_sec"] - track[end-1]["time_sec"] <= gap):
            end += 1
        rows = track[offset:end]
        best = max(rows, key=lambda row: row["pose_score"] or 0)
        result.append({"recording": path, "track_id": track_id, "activity": label,
                       "start_sec": rows[0]["time_sec"], "end_sec": rows[-1]["time_sec"],
                       "observations": len(rows), "review_status": "pending_human_review",
                       "provenance": "model_draft", "activity_confidence": None,
                       "support_confidence": {"person_detection": round(median(row["score"] for row in rows), 4),
                                              "pose": round(median(row["pose_score"] or 0 for row in rows), 4)},
                       "evidence": {"video": path, "frame_index": best["frame_index"],
                                    "time_sec": best["time_sec"], "bbox_xyxy": best["bbox_xyxy"],
                                    "pose_features": best["pose_features"]}})
        offset = end
    return result


def video_prediction(model, frames, fps, timestamp, track):
    offsets = [(i-7.5)/15 for i in range(16)]
    indexes = [round((timestamp + offset) * fps) for offset in offsets]
    window = [row for row in track if abs(row["time_sec"]-timestamp) <= .625]
    if min(indexes) < 0 or max(indexes) >= len(frames) or len(window) < 4:
        return {"activity": UNKNOWN, "reason": "insufficient clip or person-track coverage"}
    if window[0]["time_sec"] > timestamp-.35 or window[-1]["time_sec"] < timestamp+.35:
        return {"activity": UNKNOWN, "reason": "track does not cover the clip"}
    bounds = np.array([item["bbox_xyxy"] for item in window])
    left, top = np.floor(bounds[:, :2].min(axis=0)).astype(int)
    right, bottom = np.ceil(bounds[:, 2:].max(axis=0)).astype(int)
    frames_rgb = [cv2.resize(cv2.cvtColor(frames[index][top:bottom, left:right], cv2.COLOR_BGR2RGB),
                            (171, 128)) for index in indexes]
    weights = MC3_18_Weights.KINETICS400_V1
    inputs = weights.transforms()(torch.from_numpy(np.stack(frames_rgb)).permute(0, 3, 1, 2))
    with torch.inference_mode():
        values, indices = model(inputs.unsqueeze(0)).softmax(1)[0].topk(3)
    categories = weights.meta["categories"]
    scores = [{"label": categories[i], "native_score": probability}
              for probability, i in zip(values.tolist(), indices.tolist())]
    native = scores[0]["label"].lower().replace(" ", "_")
    return {"activity": native if native in CLASSES else UNKNOWN, "native_top3": scores,
            "bbox_xyxy": [int(left), int(top), int(right), int(bottom)]}


def load_video_model():
    with VIDEO_WEIGHTS.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith("a90a0ba3"):
        raise ValueError("MC3-18 checkpoint checksum mismatch")
    model = mc3_18(weights=None)
    model.load_state_dict(torch.load(VIDEO_WEIGHTS, weights_only=True, map_location="cpu"))
    return model.eval(), digest


def calculate(rows, key):
    table = {}
    for label in CLASSES:
        refs = [row for row in rows if row["reference"] == label]
        if not refs:
            table[label] = {"reference_samples": 0, "result": "not measurable"}
            continue
        tp = sum(row[key] == label for row in refs)
        predictions = sum(row[key] == label for row in rows)
        table[label] = {"reference_samples": len(refs), "correct": tp,
                        "unknown": sum(row[key] == UNKNOWN for row in refs),
                        "precision": tp / predictions if predictions else None,
                        "recall": tp / len(refs), "f1": 2 * tp / (predictions+len(refs))}
    return table


def export_evidence(annotations):
    folder = OUTPUT / "evidence"
    folder.mkdir(exist_ok=True)
    for recording_index, record in enumerate(annotations["recordings"], 1):
        events = [event for event in record["provisional_intervals"] if event["activity"] != UNKNOWN]
        if not events:
            continue
        frames, _ = decode(record["path"], record["decoded_frames"] / record["fps"])
        for event in events:
            evidence = event["evidence"]
            index = evidence["frame_index"]
            filename = f"recording-{recording_index:02d}-{event['track_id']}-frame-{index:05d}.jpg"
            if not cv2.imwrite(str(folder / filename), frames[index]):
                raise OSError(f"Could not write evidence for {record['path']}")
            evidence["image"] = f"evidence/{filename}"


def review_requirements(annotations, references):
    by_recording = defaultdict(list)
    for event in references["in_range_intervals"]:
        by_recording[event["path"]].append(event)
    boundaries = []
    for path, events in by_recording.items():
        ordered = sorted(events, key=lambda event: event["start_sec"])
        for first, second in zip(ordered, ordered[1:]):
            gap = second["start_sec"] - first["end_sec"]
            if {first["activity"], second["activity"]} == {"standing", "sitting"} and 0 <= gap <= 2:
                boundaries.append({"recording": path, "start_sec": first["end_sec"],
                                   "end_sec": second["start_sec"], "source_before": first["activity"],
                                   "source_after": second["activity"], "activity_in_gap": UNKNOWN,
                                   "status": "pending_human_review"})
    annotations["source_boundary_review"] = boundaries
    annotations["supplemental_source_annotations"] = {
        "path": "data/processed/office_data_readiness/annotation_benchmark/source_annotations.json",
        "caviar": "Walking intervals and source track boxes available for review. Do not transfer its IDs onto detector tracks without matching and review.",
        "edinburgh": "Published sitting and standing-or-walking snapshots retained. These frames are not timed transition references.",
    }
    annotations["training_permissions"] = [
        {"source": "GMDCSA24", "license": "CC BY 4.0",
         "policy": "Source-attributed supplemental use only in this pilot; preserve validation and test subjects.",
         "url": "https://zenodo.org/records/13354453"},
        {"source": "CAVIAR", "license": "CC BY-SA",
         "policy": "Track stress test only. Site, view and source-box coverage limit transfer.",
         "url": "https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/"},
        {"source": "Edinburgh", "license": "CC BY-NC-SA 3.0",
         "policy": "Keep the previously inspected sessions diagnostic only.",
         "url": "https://homepages.inf.ed.ac.uk/rbf/OFFICEDATA/"},
        {"source": "Local office footage", "license": "not verified",
         "policy": "Local review only. Exclude from training and publication pending permission."},
    ]


def compare_existing():
    """Run the video model on the exact source-aligned samples and saved person tracks."""
    result = read(OUTPUT / "benchmark.json")
    annotations = read(OUTPUT / "provisional_annotations.json")
    model, digest = load_video_model()
    result["weight_hashes"]["mc3_18"] = digest
    result["mc3_executed"] = True
    grouped = defaultdict(list)
    for row in result["sample_predictions"]:
        grouped[row["path"]].append(row)
    for record in annotations["recordings"]:
        if record["path"] not in grouped:
            continue
        frames, fps = decode(record["path"])
        for row in grouped[record["path"]]:
            if "track_id" in row:
                prediction = video_prediction(model, frames, fps, row["time_sec"],
                                              record["track_observations"][row["track_id"]])
                row.update(video=prediction["activity"], video_details=prediction)
    for split, scores in result["scores"].items():
        scores["video"] = calculate([row for row in result["sample_predictions"]
                                     if row["source_split"] == split], "video")
    save(OUTPUT, "benchmark.json", result)
    review_requirements(annotations, read(OUTPUT / "source_activity_intervals.json"))
    export_evidence(annotations)
    save(OUTPUT, "provisional_annotations.json", annotations)
    print("MC3 comparison complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pose-only", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    if args.compare_only:
        compare_existing()
        return
    detector, detector_sha = load_model(fasterrcnn_mobilenet_v3_large_320_fpn, WEIGHTS)
    with OPENCV_POSE.open("rb") as stream:
        pose_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if pose_sha != "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f":
        raise ValueError("OpenCV Zoo pose checkpoint checksum mismatch")
    pose_net = cv2.dnn.readNet(str(OPENCV_POSE))
    video_model, video_sha = None, None
    if not args.pose_only:
        video_model, video_sha = load_video_model()
    references = source_intervals()
    save(OUTPUT, "source_activity_intervals.json", references)
    by_video = defaultdict(list)
    for record in references["in_range_intervals"]:
        by_video[record["path"]].append(record)
    pilot = read(ROOT / "reports/Office_Annotation_Pilot/annotations.json")
    lobby = "data/raw/workplace_public/caviar_lobby/Walk2.mpg"
    tracks_output, rows = [], []
    for path in [*by_video, lobby, pilot["sources"]["office"]["path"]]:
        started = perf_counter()
        source = by_video.get(path, [])
        limit = 3 if path == lobby else 8 if not source else None
        frames, fps = decode(path, limit)
        gap = 1 / RATE + 1 / fps + .002
        tracks = observations(detector, pose_net, frames, fps)
        labels = {track_id: states(track, gap) for track_id, track in tracks.items()}
        events = [event for track_id, track in tracks.items()
                  for event in segments(path, track_id, track, labels[track_id], gap)]
        simultaneous = Counter(box["frame_index"] for track in tracks.values() for box in track)
        tracks_output.append({"path": path, "fps": fps, "sample_rate": RATE, "decoded_frames": len(frames),
                              "track_observations": tracks, "provisional_intervals": events,
                              "frames_with_multiple_people": sum(count > 1 for count in simultaneous.values()),
                              "elapsed_sec": perf_counter()-started})
        scored = [item for item in source if item["source_split"] in ("validation", "test")]
        for timestamp in np.arange(.5, len(frames) / fps, .5):
            active = {item["activity"] for item in scored
                      if item["start_sec"] + .5 <= timestamp <= item["end_sec"] - .5}
            if len(active) != 1:
                continue
            primary = []
            for track_id, track in tracks.items():
                nearest = min(range(len(track)), key=lambda i: abs(track[i]["time_sec"] - timestamp))
                if abs(track[nearest]["time_sec"] - timestamp) <= gap:
                    primary.append((track_id, nearest))
            row = {"path": path, "time_sec": float(timestamp), "source_split": scored[0]["source_split"],
                   "reference": active.pop(), "pose": UNKNOWN, "video": UNKNOWN}
            if len(primary) == 1:
                track_id, nearest = primary[0]
                row.update(track_id=track_id, pose=labels[track_id][nearest])
                if video_model is not None:
                    prediction = video_prediction(video_model, frames, fps, timestamp, tracks[track_id])
                    row.update(video=prediction["activity"], video_details=prediction)
            rows.append(row)
        print(path, len(tracks), dict(Counter(event["activity"] for event in events)), flush=True)
        del frames
    native = MC3_18_Weights.KINETICS400_V1.meta["categories"]
    annotations = {"box_rules": BOX_RULES, "verified_annotations": 0, "recordings": tracks_output,
         "unknown_policy": "Abstain for insufficient joints, movement evidence, or ambiguous source-person association.",
         "confidence_policy": "Person and pose scores indicate supporting evidence, not calibrated activity probability.",
         "activity_classification": "No normal/abnormal classification is generated."}
    review_requirements(annotations, references)
    export_evidence(annotations)
    save(OUTPUT, "provisional_annotations.json", annotations)
    save(OUTPUT, "benchmark.json", {"source": references["source"], "weight_hashes": {
         "person_detector": detector_sha, "pose": pose_sha, "mc3_18": video_sha},
         "native_exact_class_coverage": {label: label.replace("_", " ") in native for label in CLASSES},
         "mc3_executed": video_model is not None,
         "protocol": "Compare every 0.5 seconds with a 0.5-second margin inside source activity ranges. Validation and test subjects kept separate. Never score the pending office pilot as ground truth.",
         "scores": {split: {key: calculate([row for row in rows if row["source_split"] == split], key)
                            for key in (("pose", "video") if video_model is not None else ("pose",))}
                    for split in ("validation", "test")},
         "sample_predictions": rows})


if __name__ == "__main__":
    main()
