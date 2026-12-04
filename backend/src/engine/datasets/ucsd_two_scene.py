"""Prepare a fixed two-scene UCSD training and evaluation split."""
import json
import random
import re
from pathlib import Path

from backend.src.engine.datasets.ucsd_benchmark import convert_image_sequence_to_mp4
from backend.src.engine.evaluation.evaluator import fingerprint
from backend.src.engine.ingestion.video_loader import VideoLoader


ROOT = Path("data/raw/extracted_ucsd/UCSD_Anomaly_Dataset.v1p2/UCSDped1")
OUTPUT = Path("data/raw/ucsd_ped1")
MANIFEST = Path("data/splits/ucsd_two_scene.json")
FPS = 10


def prepare():
    labels = (ROOT / "Test/UCSDped1.m").read_text(encoding="utf-8")
    ranges = re.findall(r"\.gt_frame\s*=\s*\[([^\]]*)\]", labels)
    splits = {"train": [], "val": [], "official_test": []}
    validator = VideoLoader()
    for partition, count in (("Train", 34), ("Test", 36)):
        if partition == "Test" and len(ranges) != count:
            raise ValueError("Expected official annotations for all 36 Ped1 test clips.")
        normal = []
        for index in range(1, count + 1):
            source = ROOT / partition / f"{partition}{index:03d}"
            target = OUTPUT / partition.lower() / f"ucsd_ped1_{partition.lower()}{index:03d}.mp4"
            if not target.is_file():
                converted = convert_image_sequence_to_mp4(str(source), str(target), fps=FPS)
                if converted != str(target):
                    raise ValueError(f"MP4 conversion failed for {source}")
            metadata = validator.validate_file(str(target))
            if metadata.frame_count != 200 or metadata.fps != FPS:
                raise ValueError(f"Unexpected Ped1 frame count or FPS: {target}")
            item = {"path": target.as_posix(), "sha256": fingerprint(target), "scene": "ped1"}
            if partition == "Train":
                normal.append(item)
            else:
                intervals = [tuple(map(int, match)) for match in re.findall(r"(\d+)\s*:\s*(\d+)", ranges[index - 1])]
                if not intervals or any(not 1 <= start <= end <= 200 for start, end in intervals):
                    raise ValueError(f"Invalid ground truth for {source.name}")
                item["windows"] = [[(start - 1) / FPS, (end - 1) / FPS] for start, end in intervals]
                splits["official_test"].append(item)
        if partition == "Train":
            random.Random(42).shuffle(normal)
            splits["val"].extend(normal[:7])
            splits["train"].extend(normal[7:])

    frozen = json.loads(Path("configs/ucsd_ped2_split.json").read_text(encoding="utf-8"))
    annotations = Path("data/annotations/ucsd_ped2_annotations.json")
    if fingerprint(annotations) != frozen["annotations_sha256"]:
        raise ValueError("Ped2 annotations do not match the frozen split.")
    ped2_labels = json.loads(annotations.read_text(encoding="utf-8"))["annotations"]
    for partition in ("train", "val"):
        splits[partition].extend({**item, "scene": "ped2"} for item in frozen["splits"][partition])
    for item, annotation in zip(frozen["splits"]["official_test"], ped2_labels, strict=True):
        if Path(item["path"]).resolve() != Path(annotation["video_path"]).resolve():
            raise ValueError("Ped2 test annotations do not match the frozen split.")
        windows = [[event["start_sec"], event["end_sec"]] for event in annotation["ground_truth_events"]]
        splits["official_test"].append({**item, "scene": "ped2", "windows": windows})

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"dataset": "ucsd_ped1_ped2", "splits": splits}, indent=2), encoding="utf-8")
    print({name: len(items) for name, items in splits.items()})


if __name__ == "__main__":
    prepare()
