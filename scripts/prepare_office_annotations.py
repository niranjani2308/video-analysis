"""Prepare offline annotation drafts and run a fixed person detector benchmark."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import cv2
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.ops import box_iou


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/office_data_readiness"
OFFICE = ROOT / "reports/Office_Annotation_Pilot"
EDINBURGH = ROOT / "data/raw/workplace_public/edinburgh_office_subset"
CAVIAR = ROOT / "data/raw/workplace_public/caviar_lobby"
MOT20 = ROOT / "data/raw/workplace_public/mot20"
WEIGHTS = DATA / "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"
SCORE = 0.50
IOU = 0.50

TAXONOMY = {
    "entities": ["person", "object", "region"],
    "routine_activities": {
        "walking": "Taking steps at a walking pace.",
        "standing": "Upright and stationary on feet.",
        "sitting": "Body weight supported by a seat.",
        "sitting_down": "Transition from upright to a supported seated posture.",
        "standing_up": "Transition from a supported seat to an upright posture.",
        "bending": "Leaning down from an upright posture.",
        "kneeling": "One or both knees support the body near the floor.",
        "running": "Running gait. Significance depends on context.",
        "desk_work": "Visible interaction with a desk or equipment; can overlap posture.",
        "group_interaction": "Visible interaction among people.",
        "object_handling": "Visible placement, movement, or pickup of an object.",
    },
    "review_events": {
        "possible_fall": "A downward transition with apparent loss of support; separate intentional lowering.",
        "possible_altercation": "Observable physical interaction that warrants review; record evidence.",
        "zone_crossing": "A track crosses a configured boundary; access status is independent.",
        "after_hours_presence": "Presence during a configured period using a known recording time.",
        "unattended_object": "Object persists under a configured time and proximity rule.",
        "asset_movement": "Tracked configured asset changes location.",
        "smoke_or_fire_cue": "Visible evidence consistent with smoke or flame.",
        "camera_obstruction": "Reduced camera visibility based on visible evidence.",
    },
    "source_only": ["standing_or_walking"],
    "classifications": ["normal", "abnormal", "context_dependent", "uncertain"],
    "provenance": ["dataset_provided", "pilot_pending_review", "model_draft", "human_verified"],
    "rules": [
        "Use independent labels per track and allow overlapping activities.",
        "Track identifiers are local to one recording; never use employee identity.",
        "Use original source pixels in xyxy format and seconds relative to the recording.",
        "Record first and last observed timestamps; document sample spacing and gaps.",
        "Leave uncertain activities unlabeled and review transitions in context.",
        "Classify significance separately from visible activity using documented site rules.",
    ],
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(folder, name, value):
    (folder / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def repo_path(path):
    return path.relative_to(ROOT).as_posix()


def edinburgh_frames():
    frames = []
    for day in read(EDINBURGH / "collection_manifest.json")["days"]:
        first = datetime.fromisoformat(day["frames"][0]["capture_time_source_local"])
        for frame in day["frames"]:
            captured = datetime.fromisoformat(frame["capture_time_source_local"])
            boxes = []
            for x, y, width, height, label in frame["source_boxes"]:
                activity = {1: "standing_or_walking", 2: "sitting", 3: "group_interaction", 4: "possible_fall"}[label]
                # The source uses MATLAB image coordinates. Keep the raw row for review.
                boxes.append({"bbox_xyxy": [x - 1, y - 1, x - 1 + width, y - 1 + height],
                              "entity": "person" if label in (1, 2, 4) else "region",
                              "activities": [activity], "source_class": label,
                              "source_box": [x, y, width, height], "track_id": None})
            frames.append({"recording_id": f"edinburgh_day_{day['day']:02d}",
                           "time_sec": (captured - first).total_seconds(),
                           "capture_time_source_local": frame["capture_time_source_local"],
                           "path": repo_path(EDINBURGH / frame["file"]), "boxes": boxes})
    return frames


def caviar_annotations(retained):
    recordings = []
    for source in read(CAVIAR / "manifest.json")["entries"]:
        if source["path"] not in retained:
            continue
        fps, width, height = (source[key] for key in ("reported_fps", "width", "height"))
        frames, intervals, latest = [], [], {}
        for frame in ET.parse(ROOT / source["annotation"]).getroot().findall("frame"):
            frame_index = int(frame.get("number"))
            time_sec = round(frame_index / fps, 6)
            boxes = []
            for obj in frame.findall("./objectlist/object"):
                box = obj.find("box")
                if box is None:
                    continue
                x, y, w, h = (float(box.get(key)) for key in ("xc", "yc", "w", "h"))
                coordinates = [max(0, x - w / 2), max(0, y - h / 2),
                               min(width, x + w / 2), min(height, y + h / 2)]
                if coordinates[0] >= coordinates[2] or coordinates[1] >= coordinates[3]:
                    continue
                hypotheses = [{tag.tag: tag.text for tag in hyp}
                              for hyp in obj.findall("./hypothesislist/hypothesis")]
                track_id = f"source-{obj.get('id')}"
                activities = sorted({"walking" for item in hypotheses if item.get("movement") == "walking"})
                boxes.append({"source_track_id": track_id, "bbox_xyxy": coordinates,
                              "source_hypotheses": hypotheses, "activities": activities})
                for activity in activities:
                    key = track_id, activity
                    previous = latest.get(key)
                    if previous is None or previous["last_frame"] + 1 != frame_index:
                        previous = {"track_id": track_id, "activity": activity, "start_sec": time_sec,
                                    "end_sec": time_sec, "last_frame": frame_index}
                        intervals.append(previous)
                        latest[key] = previous
                    previous.update(end_sec=time_sec, last_frame=frame_index)
            if boxes:
                frames.append({"frame_index": frame_index, "time_sec": time_sec, "boxes": boxes})
        recordings.append({"path": source["path"], "original_annotations": source["annotation"],
                           "provenance": "dataset_provided", "frames": frames, "intervals": intervals})
    return recordings


def mot20_annotations(retained):
    movie = repo_path(MOT20 / "MOT20-01-raw.mp4")
    if movie not in retained:
        return None
    annotation = MOT20 / "MOT20-01-gt.txt"
    width, height = (retained[movie][key] for key in ("width", "height"))
    frames = defaultdict(list)
    with annotation.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            frame, track, x, y, w, h, valid, label, visibility = map(float, row)
            if valid != 1 or label != 1:
                continue
            xyxy = [max(0, (x - 1) * width / 1920), max(0, (y - 1) * height / 1080),
                    min(width, (x - 1 + w) * width / 1920), min(height, (y - 1 + h) * height / 1080)]
            if xyxy[0] < xyxy[2] and xyxy[1] < xyxy[3]:
                frames[int(frame) - 1].append({"track_id": f"source-{int(track)}",
                                               "bbox_xyxy": xyxy, "visibility": visibility,
                                               "entity": "person", "activities": []})
    return {"path": movie, "source_annotations": repo_path(annotation),
            "provenance": "dataset_provided", "source_geometry": [1920, 1080],
            "frames": [{"frame_index": frame, "time_sec": frame / retained[movie]["reported_fps"],
                        "boxes": boxes} for frame, boxes in sorted(frames.items())]}


def predict(model, image):
    tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    start = perf_counter()
    with torch.inference_mode():
        result = model([tensor.to(dtype=torch.float32).div(255)])[0]
    elapsed = perf_counter() - start
    boxes = [{"bbox_xyxy": box, "score": score}
             for box, score, label in zip(result["boxes"].tolist(), result["scores"].tolist(),
                                          result["labels"].tolist())
             if label == 1 and score >= SCORE]
    return boxes, elapsed


def overlap(left, right):
    if not left or not right:
        return torch.zeros((len(left), len(right)))
    return box_iou(torch.tensor([box["bbox_xyxy"] for box in left], dtype=torch.float32),
                   torch.tensor([box["bbox_xyxy"] for box in right], dtype=torch.float32))


def compare(predictions, reference):
    ious = overlap(predictions, reference)
    matched = set()
    for row in ious:
        for index in row.argsort(descending=True).tolist():
            if row[index] < IOU:
                break
            if index not in matched:
                matched.add(index)
                break
    return len(matched), len(predictions) - len(matched), len(reference) - len(matched)


def benchmark(model, frames):
    tallies = defaultdict(Counter)
    for frame in frames:
        image = cv2.imread(str(ROOT / frame["path"]))
        if image is None:
            raise ValueError(f"Cannot decode {frame['path']}")
        predictions, elapsed = predict(model, image)
        reference = [box for box in frame["boxes"] if box["entity"] == "person"]
        tp, fp, fn = compare(predictions, reference)
        tallies[frame["recording_id"]].update(
            {"frames": 1, "tp": tp, "unmatched_predictions": fp, "fn": fn, "inference_sec": elapsed})
        frame["model_predictions"] = predictions
    tallies["total"].update({key: sum(counts[key] for counts in tallies.values())
                             for key in ("frames", "tp", "unmatched_predictions", "fn", "inference_sec")})
    for counts in tallies.values():
        tp, fp, fn = (counts[key] for key in ("tp", "unmatched_predictions", "fn"))
        counts["precision_against_source"] = tp / (tp + fp) if tp + fp else None
        counts["recall_against_source"] = tp / (tp + fn) if tp + fn else None
        counts["f1_against_source"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        counts["mean_cpu_ms"] = 1000 * counts["inference_sec"] / counts["frames"]
    return tallies


def assign_tracks(boxes, previous, next_id):
    ious = overlap(boxes, previous)
    candidates = sorted(((float(ious[i, j]), i, j) for i in range(len(boxes))
                         for j in range(len(previous)) if ious[i, j] >= 0.35), reverse=True)
    used = set()
    for _, i, j in candidates:
        if "track_id" not in boxes[i] and j not in used:
            boxes[i]["track_id"] = previous[j]["track_id"]
            used.add(j)
    for box in boxes:
        if "track_id" not in box:
            box["track_id"] = f"draft-{next_id:04d}"
            next_id += 1
        box.update(entity="person", activities=[], classification="uncertain",
                   provenance="model_draft", review_status="pending_human_review")
    return next_id


def prepare_pilot(model, retained, folder, pilot):
    images_path = folder / "pilot_frames"
    images_path.mkdir(exist_ok=True)
    drafts, spans = [], {}
    next_id = 1
    for marker in pilot["frames"]:
        source = pilot["sources"][marker["source_id"]]
        if source["path"] not in retained:
            continue
        if retained[source["path"]]["sha256"] != source["sha256"]:
            raise ValueError("Pilot and retained manifest hashes differ")
        video = cv2.VideoCapture(str(ROOT / source["path"]))
        fps = source["fps"]
        center = marker["frame_index"]
        step = max(1, round(fps / 5))
        previous = []
        try:
            for index in range(max(0, center - 5 * step), center + 5 * step + 1, step):
                video.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = video.read()
                if not ok:
                    previous = []
                    continue
                predictions, _ = predict(model, image)
                next_id = assign_tracks(predictions, previous, next_id)
                time_sec = round(index / fps, 6)
                for box in predictions:
                    track = spans.setdefault(box["track_id"], {"recording_id": marker["source_id"],
                                             "start_sec": time_sec, "activity": None})
                    track["end_sec"] = time_sec
                name = f"{marker['source_id']}_f{index:05d}.jpg"
                if not cv2.imwrite(str(images_path / name), image):
                    raise OSError(f"Cannot write {name}")
                height, width = image.shape[:2]
                drafts.append({"filename": name, "recording_id": marker["source_id"],
                               "frame_index": index, "time_sec": time_sec, "width": width,
                               "height": height, "boxes": predictions})
                previous = predictions
        finally:
            video.release()
    return drafts, spans


def cvat_export(folder, drafts):
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    for index, frame in enumerate(sorted(drafts, key=lambda item: item["filename"])):
        node = ET.SubElement(root, "image", id=str(index), name=frame["filename"],
                             width=str(frame["width"]), height=str(frame["height"]))
        for prediction in frame["boxes"]:
            points = {key: f"{value:.3f}" for key, value in
                      zip(("xtl", "ytl", "xbr", "ybr"), prediction["bbox_xyxy"])}
            box = ET.SubElement(node, "box", label="Person", source="auto", occluded="0",
                                z_order="0", **points)
            ET.SubElement(box, "attribute", name="track_id").text = prediction["track_id"]
            ET.SubElement(box, "attribute", name="review_status").text = "pending_human_review"
    ET.indent(root)
    ET.ElementTree(root).write(folder / "cvat_person_drafts.xml", encoding="utf-8", xml_declaration=True)
    assert len(ET.parse(folder / "cvat_person_drafts.xml").findall(".//box")) == sum(
        len(frame["boxes"]) for frame in drafts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "annotation_benchmark")
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    entries = read(DATA / "usable_manifest.json")["entries"]
    retained = {entry["path"]: entry for entry in entries}
    assert len(retained) == len(entries) == len({item["sha256"] for item in entries})
    pilot = read(OFFICE / "annotations.json")
    reference = edinburgh_frames()
    caviar = caviar_annotations(retained)
    save(folder, "taxonomy.json", TAXONOMY)
    mot20 = mot20_annotations(retained)
    save(folder, "source_annotations.json", {"edinburgh": reference, "caviar": caviar, "mot20": mot20})
    train = [item["path"] for item in caviar]
    validation = [source["path"] for source in pilot["sources"].values() if source["path"] in retained]
    test = [frame["path"] for frame in reference]
    assert not (set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test))
    assert len({retained[path]["source_url"] for path in train if retained[path]["source_url"]}) <= 1
    save(folder, "split_manifest.json", {
        "verified_training": [],
        "training_candidate_sources": train,
        "validation_annotation_review": validation,
        "test_only": test,
        "mot20_role": "Existing person tracking reference; reserved separately because of prior baseline use.",
        "excluded_pilot_sources": [source["path"] for source in pilot["sources"].values()
                                   if source["path"] not in retained],
        "retained_videos": list(retained.values()),
        "policy": ["Keep each source recording, camera where known, and its derivatives together.",
                   "Treat both Edinburgh days as one camera group.",
                   "Reserve office pilot for validation after annotation and permission review.",
                   "CAVIAR is a candidate only, pending coverage and use review.",
                   "Original model splits and unassigned source roles remain in the retained manifest."],
    })
    save(folder, "pilot_reference_pending.json", pilot)
    with WEIGHTS.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith("907ea3f9"):
        raise ValueError("Official checkpoint hash prefix mismatch")
    torch.set_num_threads(4)
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()
    predict(model, cv2.imread(str(ROOT / reference[0]["path"])))
    metrics = benchmark(model, reference)
    save(folder, "person_benchmark.json", {
        "model": "Faster R-CNN MobileNetV3 Large 320 FPN COCO_V1", "sha256": digest,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "score_threshold": SCORE, "iou_threshold": IOU,
        "protocol": "Score-ordered one-to-one match; source coverage may be incomplete.",
        "metrics": metrics, "frames": reference,
    })
    drafts, spans = prepare_pilot(model, retained, folder, pilot)
    by_marker = {(frame["recording_id"], frame["frame_index"]): frame["boxes"] for frame in drafts}
    comparisons = []
    for marker in pilot["frames"]:
        predictions = by_marker.get((marker["source_id"], marker["frame_index"]))
        if predictions is not None:
            matched, extra, missing = compare(predictions, marker["annotations"])
            comparisons.append({"image": marker["filename"], "matches": matched,
                                "unmatched_drafts": extra, "unmatched_sparse_reference": missing})
    save(folder, "person_drafts_pending.json", {"frames": drafts, "draft_track_spans": spans,
         "sparse_pending_pilot_comparison": comparisons, "verified_annotations": 0})
    cvat_export(folder, drafts)
    print(json.dumps({"benchmark": metrics, "pilot_frames": len(drafts),
                      "pilot_draft_boxes": sum(len(frame["boxes"]) for frame in drafts),
                      "pilot_draft_tracks": len(spans),
                      "sparse_pilot_comparison": comparisons,
                      "mot20_reference_boxes": sum(len(frame["boxes"]) for frame in mot20["frames"]) if mot20 else 0,
                      "caviar_source_boxes": sum(len(frame["boxes"]) for item in caviar for frame in item["frames"]),
                      "caviar_walking_intervals": sum(len(item["intervals"]) for item in caviar)}, indent=2))


if __name__ == "__main__":
    main()
