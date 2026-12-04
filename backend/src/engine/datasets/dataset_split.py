"""Video-level reproducible dataset splitting to eliminate frame leakage."""
import os
import json
import hashlib
from typing import Dict, List, Tuple
import yaml

from backend.src.engine.utils.logger import get_logger
from backend.src.engine.utils.reproducibility import set_seed

logger = get_logger("dataset_split")


def calculate_sha256(file_path: str) -> str:
    """Calculate file SHA-256 for integrity and split provenance."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class VideoSplitter:
    """Partitions video collections into disjoint train, val, and test subsets at video level."""

    def __init__(
        self,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        seed: int = 42
    ):
        if val_ratio + test_ratio >= 1.0:
            raise ValueError("Sum of val_ratio and test_ratio must be less than 1.0")
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def split_videos(
        self,
        video_files: List[str],
        output_manifest_path: str | None = None
    ) -> Dict[str, List[Dict[str, str]]]:
        """Split video paths deterministically into train, val, and test sets."""
        set_seed(self.seed)
        # Sort for deterministic permutation
        sorted_files = sorted(video_files)
        import random
        shuffled = list(sorted_files)
        random.seed(self.seed)
        random.shuffle(shuffled)

        n = len(shuffled)
        if n == 0:
            raise ValueError("Cannot split an empty list of video files.")

        n_test = max(1, int(round(n * self.test_ratio))) if n >= 3 else 0
        n_val = max(1, int(round(n * self.val_ratio))) if n - n_test >= 2 else 0
        n_train = n - n_val - n_test

        if n_train <= 0:
            # Fallback for very small collections (e.g. fixtures with 2 videos)
            n_train = max(1, n - 1)
            n_val = n - n_train
            n_test = 0

        train_files = shuffled[:n_train]
        val_files = shuffled[n_train:n_train + n_val]
        test_files = shuffled[n_train + n_val:]

        # Verify disjointness
        s_train = set(train_files)
        s_val = set(val_files)
        s_test = set(test_files)
        assert s_train.isdisjoint(s_val), "Train and Val splits share videos!"
        assert s_train.isdisjoint(s_test), "Train and Test splits share videos!"
        assert s_val.isdisjoint(s_test), "Val and Test splits share videos!"

        manifest = {
            "seed": self.seed,
            "total_videos": n,
            "splits": {
                "train": [{"path": p, "name": os.path.basename(p), "sha256": calculate_sha256(p) if os.path.exists(p) else ""} for p in train_files],
                "val": [{"path": p, "name": os.path.basename(p), "sha256": calculate_sha256(p) if os.path.exists(p) else ""} for p in val_files],
                "test": [{"path": p, "name": os.path.basename(p), "sha256": calculate_sha256(p) if os.path.exists(p) else ""} for p in test_files],
            }
        }

        if output_manifest_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_manifest_path)), exist_ok=True)
            with open(output_manifest_path, "w", encoding="utf-8") as f:
                if output_manifest_path.endswith((".yaml", ".yml")):
                    yaml.dump(manifest, f, default_flow_style=False)
                else:
                    json.dump(manifest, f, indent=2)
            logger.info("Saved split manifest to %s", output_manifest_path)

        return manifest
