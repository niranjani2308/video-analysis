"""Compare UR Fall training with and without labeled IMVIA clips."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from torch import nn

from backend.src.engine.training.train_fall_v2 import features, score, statistics
from backend.src.engine.training.train_ur_fall_pilot import FEATURES, LABELS


UR = Path("data/raw/workplace_public/ur_fall/v2_split.json")
IMVIA = Path("data/raw/workplace_public/imvia_fall/manifest.json")
CHECKPOINT = Path("experiments/checkpoints/workplace_fall_baseline.pt")
REPORT = Path("experiments/results/workplace_fall_baseline.json")


def fit(rows):
    x = torch.tensor([row["features"] for row in rows], dtype=torch.float32)
    y = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    offset = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    x = (x - offset) / scale
    torch.manual_seed(42)
    model = nn.Linear(len(FEATURES), 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.1)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(100):
        optimizer.zero_grad()
        loss(model(x).flatten(), y).backward()
        optimizer.step()
    return model, offset, scale


def evaluate(rows, model, threshold):
    scores = score([row["features"] for row in rows], *model)
    result = statistics([row["label"] for row in rows], scores, threshold)
    return {**result, "clips": [row["path"] for row in rows]}


def run(ffmpeg):
    groups = {key: [] for key in ("train", "validation", "test")}
    seen = set()
    sources = {
        "Coffee_room_01": "train",
        "Coffee_room_02": "validation",
        "Home_01": "test",
    }

    def verify(path, expected_hash):
        with Path(path).open("rb") as video:
            digest = hashlib.file_digest(video, "sha256").hexdigest()
        if digest != expected_hash or digest in seen:
            raise ValueError(f"Changed or duplicate clip: {path}")
        seen.add(digest)

    def add(path, label, split, source, *, composite=False, start=0, end=None, decoded_path=None):
        groups[split].append({
            "path": path, "label": label, "source": source,
            "start_sec": start, "end_sec": end,
            "features": features(
                decoded_path or path, crop=composite, start=start,
                end=end if end is not None else float("inf"),
            ),
        })

    for row in json.loads(UR.read_text(encoding="utf-8"))["entries"]:
        verify(row["path"], row["sha256"])
        add(row["path"], LABELS[row["label"]], row["split"], "UR Fall", composite=True)
    imvia_bytes = IMVIA.read_bytes()
    imvia = json.loads(imvia_bytes)
    for row in imvia["entries"]:
        path, scene = row["video"], row["scene"]
        verify(path, row["sha256"])
        # Convert the legacy AVI to a video-only format OpenCV can decode on Windows.
        decoded = Path("data/processed/imvia_fall") / scene / f"{Path(path).stem}.mp4"
        decoded.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", path, "-map", "0:v:0", "-an", "-c:v", "libx264", "-crf", "12",
            "-pix_fmt", "yuv420p", str(decoded),
        ], check=True)
        if row["label"] == 0:
            add(path, 0, sources[scene], scene, decoded_path=str(decoded))
            continue
        first, last = row["start_frame"] / 25, row["end_frame"] / 25
        # Select equally long windows and leave a gap before the annotated fall.
        duration = min(max(last - first, 0.5), first - 0.3)
        if duration < 0.5:
            continue
        add(path, 0, sources[scene], scene, start=first - 0.3 - duration,
            end=first - 0.3, decoded_path=str(decoded))
        add(path, 1, sources[scene], scene, start=first, end=first + duration, decoded_path=str(decoded))

    for scene, split in sources.items():
        if {row["label"] for row in groups[split] if row["source"] == scene} != {0, 1}:
            raise ValueError(f"Both fall and non-fall clips are required for {scene}")

    baseline = fit([row for row in groups["train"] if row["source"] == "UR Fall"])
    expanded = fit(groups["train"])
    comparison = {}
    candidates = (0.3, 0.4, 0.5, 0.6, 0.7)
    for name, model in (("ur_only", baseline), ("ur_and_imvia", expanded)):
        validation = [evaluate(groups["validation"], model, value) for value in candidates]
        selected = max(validation, key=lambda result: (result["f1"] or 0, -abs(result["threshold"] - 0.5)))
        threshold = selected["threshold"]
        comparison[name] = {
            "validation": selected,
            "test": {
                source: evaluate([row for row in groups["test"] if row["source"] == source], model, threshold)
                for source in ("UR Fall", "Home_01")
            },
        }

    model, offset, scale = expanded
    manifest_sha256 = hashlib.sha256(imvia_bytes).hexdigest()
    torch.save({
        "model_state_dict": model.state_dict(), "feature_offset": offset, "feature_scale": scale,
        "features": FEATURES, "sample_fps": 10, "frame_size": (128, 128),
        "imvia_manifest_sha256": manifest_sha256,
        "threshold": comparison["ur_and_imvia"]["validation"]["threshold"],
    }, CHECKPOINT)
    report = {
        "comparison": comparison,
        "splits": {key: [{k: v for k, v in row.items() if k != "features"} for row in rows]
                   for key, rows in groups.items()},
        "threshold_candidates": candidates,
        "imvia": {"source": imvia["source"], "license": imvia["license"], "manifest_sha256": manifest_sha256},
        "limitations": (
            "Staged data; IMVIA negatives can be pre-fall windows from the same clip and split. "
            "Ground-truth windows evaluate classification. Event timing, actor independence and office-camera "
            "field performance remain unverified."
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {CHECKPOINT} and {REPORT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to the FFmpeg executable")
    run(parser.parse_args().ffmpeg)
