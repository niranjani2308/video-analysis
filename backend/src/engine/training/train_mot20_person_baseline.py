"""Train a CPU HOG/linear-SVM person crop baseline on the local MOT20 sample."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.svm import LinearSVC

DATA = Path("data/raw/workplace_public/mot20")
OUTPUT = Path("experiments/results/mot20_person_baseline.json")
CHECKPOINT = Path("experiments/checkpoints/mot20_person_baseline.npz")
RANGES = {"train": (1, 230), "validation": (250, 315), "test": (335, 429)}
SIZE = (64, 128)


def gradient_histograms(patch):
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=1)
    magnitudes = np.hypot(gx, gy)
    orientation = (np.arctan2(gy, gx) % np.pi) * (9 / np.pi)
    bins = np.floor(orientation).astype(np.int64) % 9
    cells = (np.arange(128)[:, None] // 8) * 8 + np.arange(64)[None, :] // 8
    hist = np.bincount((cells * 9 + bins).ravel(), weights=magnitudes.ravel(), minlength=16*8*9)
    hist = hist.reshape(16, 8, 9)
    blocks = np.concatenate((hist[:-1, :-1], hist[1:, :-1], hist[:-1, 1:], hist[1:, 1:]), axis=2)
    return (blocks / np.maximum(np.linalg.norm(blocks, axis=2, keepdims=True), 1e-6)).ravel()


def partition(track_id):
    bucket = (track_id * 73) % 100
    return "train" if bucket < 60 else "validation" if bucket < 80 else "test"


def summary(y, scores, cutoff):
    flags = scores >= cutoff
    precision, recall, f1, _ = precision_recall_fscore_support(y, flags, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "roc_auc": float(roc_auc_score(y, scores)), "true_negatives": int(tn), "false_positives": int(fp),
            "false_negatives": int(fn), "true_positives": int(tp), "patches": len(y)}


def train():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    movie, labels = "MOT20-01-raw.mp4", "MOT20-01-gt.txt"
    for name in (movie, labels):
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        if digest != manifest["files"][name]["sha256"]:
            raise ValueError(f"Changed input: {name}")
    annotations = np.loadtxt(DATA / labels, delimiter=",")
    rng = np.random.default_rng(42)
    samples = {name: {"x": [], "y": [], "tracks": set(), "frames": set()} for name in RANGES}
    cap = cv2.VideoCapture(str(DATA / movie))
    frame = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frame += 1
            if (frame - 1) % 4:
                continue
            split = next((name for name, (start, end) in RANGES.items() if start <= frame <= end), None)
            if split is None:
                continue
            height, width = image.shape[:2]
            annotations_here = annotations[annotations[:, 0] == frame].copy()
            annotations_here[:, 2:6] *= (width / 1920, height / 1080, width / 1920, height / 1080)
            boxes = annotations_here[:, 2:6]
            positives = [row for row in annotations_here
                         if row[6] == 1 and row[7] == 1 and row[8] >= .65 and partition(int(row[1])) == split]
            if not positives:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            group = samples[split]
            for j in rng.permutation(len(positives))[:12]:
                row = positives[j]
                x, y, w, h = [round(value) for value in row[2:6]]
                if min(w, h) < 24 or x < 0 or y < 0 or x+w > width or y+h > height:
                    continue
                for _ in range(160):
                    nx = int(rng.integers(0, width - w + 1))
                    ny = int(rng.integers(0, height - h + 1))
                    overlaps = ((boxes[:, 0] < nx+w) & (nx < boxes[:, 0]+boxes[:, 2])
                                & (boxes[:, 1] < ny+h) & (ny < boxes[:, 1]+boxes[:, 3]))
                    if not overlaps.any():
                        break
                else:
                    continue
                for bx, by, label in ((x, y, 1), (nx, ny, 0)):
                    patch = cv2.resize(gray[by:by+h, bx:bx+w], SIZE, interpolation=cv2.INTER_AREA)
                    group["x"].append(gradient_histograms(patch))
                    group["y"].append(label)
                group["tracks"].add(int(row[1]))
                group["frames"].add(frame)
    finally:
        cap.release()
    if frame != manifest["frames"] or any(not v["x"] for v in samples.values()):
        raise ValueError(f"Expected all video frames and nonempty partitions: {frame}, {[len(v['x']) for v in samples.values()]}")
    train_data, validation, test = (samples[name] for name in RANGES)
    classifier = LinearSVC(C=0.01, dual="auto", random_state=42)
    classifier.fit(train_data["x"], train_data["y"])
    validation_scores = classifier.decision_function(validation["x"])
    candidates = np.r_[0.0, np.quantile(validation_scores, np.linspace(.05, .95, 19))]
    threshold = float(max(candidates, key=lambda cut: (
        summary(validation["y"], validation_scores, cut)["f1"], -abs(cut),
    )))
    validation_metrics = summary(validation["y"], validation_scores, threshold)
    test_metrics = summary(test["y"], classifier.decision_function(test["x"]), threshold)
    report = {
        "source": manifest["source"], "task": "Person vs background crop classification",
        "model": "OpenCV/NumPy gradient histograms and scikit-learn LinearSVC",
        "limits": ["One camera and video; test frames and positive track IDs are disjoint, not independent sites.",
                   "Ground-truth crops and sampled background are supplied. Metrics do not measure full-frame localization, access, or alert accuracy."],
        "split": {name: {"frame_range": RANGES[name], "sampled_frames": len(s["frames"]),
                         "positive_tracks": sorted(s["tracks"]), "patches": len(s["y"])} for name,s in samples.items()},
        "annotation_size": [1920, 1080], "annotation_boxes_scaled_to_decoded_video": True,
        "threshold": threshold, "validation": validation_metrics, "test": test_metrics,
        "checkpoint": CHECKPOINT.as_posix(),
    }
    for a, b in (("train","validation"),("train","test"),("validation","test")):
        assert samples[a]["tracks"].isdisjoint(samples[b]["tracks"])
        assert samples[a]["frames"].isdisjoint(samples[b]["frames"])
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CHECKPOINT, coefficients=classifier.coef_, intercept=classifier.intercept_,
             threshold=threshold, window_size=SIZE, block_size=(16,16),
             block_stride=(8,8), cell_size=(8,8), bins=9)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"counts":{name:len(v["y"]) for name,v in samples.items()},"test":test_metrics}, indent=2))


if __name__ == "__main__":
    train()
