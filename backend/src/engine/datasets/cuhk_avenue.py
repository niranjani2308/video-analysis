"""Index selected CUHK Avenue clips acquired from Kaggle."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from backend.src.engine.evaluation.evaluator import fingerprint
from backend.src.engine.ingestion.video_loader import VideoLoader


ROOT = Path("data/raw/kaggle/cuhk_avenue")
MANIFEST = Path("data/splits/cuhk_avenue_kaggle.json")
SOURCE = "https://www.kaggle.com/datasets/hihnguynth/cuhk-avenue-dataset"


def prepare(*, test_only=False):
    validator = VideoLoader(max_duration_seconds=600)
    splits = {"train": [], "val": [], "official_test": []}
    normal_clips = sorted((ROOT / "training_videos").glob("*.avi"))
    test_clips = sorted((ROOT / "testing_videos").glob("*.avi"))
    if test_only:
        normal_clips = []
    elif len(normal_clips) < 2:
        raise ValueError("Avenue training requires at least two normal clips.")
    for index, clip in enumerate(normal_clips):
        validator.validate_file(str(clip))
        split = "val" if index == len(normal_clips) - 1 else "train"
        splits[split].append({"path": clip.as_posix(), "sha256": fingerprint(clip), "scene": "avenue"})
    for clip in test_clips:
        mask = ROOT / "testing_label_mask" / f"{int(clip.stem)}_label.mat"
        if not mask.is_file():
            continue
        video = validator.validate_file(str(clip))
        frames = loadmat(mask, variable_names=["volLabel"])["volLabel"].ravel()
        if len(frames) != video.frame_count:
            raise ValueError(f"Frame and annotation counts differ in {clip.name}.")
        label = np.array([bool(np.any(frame)) for frame in frames], dtype=np.int8)
        boundaries = np.flatnonzero(np.diff(np.pad(label, 1)))
        windows = [[begin / video.fps, (end - 1) / video.fps] for begin, end in boundaries.reshape(-1, 2)]
        splits["official_test"].append({
            "path": clip.as_posix(), "sha256": fingerprint(clip), "scene": "avenue",
            "windows": windows, "annotation_sha256": fingerprint(mask),
        })
    if not splits["official_test"]:
        raise ValueError("No Avenue test video has a matching annotation file.")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"dataset": "cuhk_avenue_kaggle_subset", "source": SOURCE, "splits": splits}, indent=2), encoding="utf-8")
    print({name: len(items) for name, items in splits.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-only", action="store_true", help="Index labeled test clips only")
    prepare(test_only=parser.parse_args().test_only)
