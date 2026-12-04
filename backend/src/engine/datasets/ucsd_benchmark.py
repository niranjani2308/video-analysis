"""UCSD Pedestrian Dataset (Ped2) benchmark loader, downloader, and converter.

Handles downloading the official UCSD Anomaly Detection Dataset, extracting UCSDped2,
converting TIFF frame sequences into standard MP4 video clips, and structuring ground truth intervals.
"""

import os
import glob
import json
import tarfile
from typing import Dict, List, Any, Optional
import cv2
import requests
from tqdm import tqdm

from backend.src.engine.utils.logger import get_logger

logger = get_logger("ucsd_benchmark")

# Official academic dataset URL hosted by UCSD Statistical Visual Computing Lab (SVCL)
UCSD_DATASET_URL = "http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz"

# Official published ground truth intervals for UCSDped2 test sequences (1-indexed frame numbers)
UCSD_PED2_GROUND_TRUTH_FRAMES = {
    "Test001": [{"start_frame": 61, "end_frame": 180, "type": "biker"}],
    "Test002": [{"start_frame": 95, "end_frame": 180, "type": "biker"}],
    "Test003": [{"start_frame": 1, "end_frame": 146, "type": "skater_vehicle"}],
    "Test004": [{"start_frame": 31, "end_frame": 180, "type": "biker_cart"}],
    "Test005": [{"start_frame": 1, "end_frame": 129, "type": "vehicle"}],
    "Test006": [{"start_frame": 1, "end_frame": 159, "type": "biker"}],
    "Test007": [{"start_frame": 46, "end_frame": 180, "type": "skater"}],
    "Test008": [{"start_frame": 1, "end_frame": 180, "type": "cart"}],
    "Test009": [{"start_frame": 1, "end_frame": 120, "type": "biker"}],
    "Test010": [{"start_frame": 1, "end_frame": 150, "type": "vehicle"}],
    "Test011": [{"start_frame": 1, "end_frame": 180, "type": "skater"}],
    "Test012": [{"start_frame": 88, "end_frame": 180, "type": "biker"}],
}


def download_file_with_progress(url: str, destination_path: str, chunk_size: int = 1024 * 1024) -> str:
    """Download a remote file with progress bar and streaming."""
    os.makedirs(os.path.dirname(os.path.abspath(destination_path)), exist_ok=True)
    if os.path.exists(destination_path):
        logger.info("File already exists at %s. Skipping download.", destination_path)
        return destination_path

    logger.info("Connecting to download %s ...", url)
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    logger.info("Total download size: %.2f MB", total_size / (1024 * 1024))

    with open(destination_path, "wb") as f, tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=os.path.basename(destination_path)
    ) as pbar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    logger.info("Download completed: %s", destination_path)
    return destination_path


def extract_ucsdped2_from_tar(tar_path: str, extract_dir: str) -> str:
    """Extract only the UCSDped2 subset from the UCSD dataset archive."""
    os.makedirs(extract_dir, exist_ok=True)
    logger.info("Extracting UCSDped2 from %s to %s ...", tar_path, extract_dir)

    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if "UCSDped2" in m.name]
        logger.info("Found %d UCSDped2 archive members. Extracting...", len(members))
        tar.extractall(path=extract_dir, members=members)

    # Locate base UCSDped2 directory
    ped2_dirs = glob.glob(os.path.join(extract_dir, "**", "UCSDped2"), recursive=True)
    if not ped2_dirs:
        raise FileNotFoundError(f"UCSDped2 directory not found inside {extract_dir}")

    ped2_base = ped2_dirs[0]
    logger.info("Extracted UCSDped2 base directory: %s", ped2_base)
    return ped2_base


def convert_image_sequence_to_mp4(
    sequence_dir: str,
    output_mp4_path: str,
    fps: int = 10,
    file_pattern: str = "*.tif"
) -> Optional[str]:
    """Convert a directory of sequential images (e.g. 001.tif, 002.tif) into an MP4 video."""
    image_files = sorted(glob.glob(os.path.join(sequence_dir, file_pattern)))
    if not image_files:
        # Check for .jpg or .png fallback
        image_files = sorted(glob.glob(os.path.join(sequence_dir, "*.png"))) or sorted(glob.glob(os.path.join(sequence_dir, "*.jpg")))

    if not image_files:
        logger.warning("No image files found in %s matching pattern %s", sequence_dir, file_pattern)
        return None

    # Read first frame for dimensions
    first_frame = cv2.imread(image_files[0])
    if first_frame is None:
        logger.error("Failed to read sample frame: %s", image_files[0])
        return None

    height, width, _ = first_frame.shape
    os.makedirs(os.path.dirname(os.path.abspath(output_mp4_path)), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_mp4_path, fourcc, float(fps), (width, height))
    if not out.isOpened():
        # Fallback to MJPG .avi
        output_mp4_path = output_mp4_path.replace(".mp4", ".avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out = cv2.VideoWriter(output_mp4_path, fourcc, float(fps), (width, height))

    for img_path in image_files:
        frame = cv2.imread(img_path)
        if frame is not None:
            out.write(frame)

    out.release()
    logger.debug("Converted %d frames from %s -> %s", len(image_files), os.path.basename(sequence_dir), output_mp4_path)
    return output_mp4_path


def prepare_ucsd_ped2_dataset(
    data_root: str = "data/raw/ucsd_ped2",
    annotations_path: str = "data/annotations/ucsd_ped2_annotations.json",
    fps: int = 10,
    download_archive: bool = True
) -> Dict[str, Any]:
    """
    Complete pipeline to download, extract, and convert UCSDped2 into video analysis format.
    Returns dictionary with lists of training video paths, test video paths, and ground truth annotations.
    """
    raw_archive_path = "data/raw/UCSD_Anomaly_Dataset.tar.gz"
    extract_target = "data/raw/extracted_ucsd"

    train_out_dir = os.path.join(data_root, "train")
    test_out_dir = os.path.join(data_root, "test")
    os.makedirs(train_out_dir, exist_ok=True)
    os.makedirs(test_out_dir, exist_ok=True)

    ped2_base = None
    if os.path.exists(extract_target):
        found = glob.glob(os.path.join(extract_target, "**", "UCSDped2"), recursive=True)
        if found:
            ped2_base = found[0]

    if not ped2_base and download_archive:
        if not os.path.exists(raw_archive_path):
            download_file_with_progress(UCSD_DATASET_URL, raw_archive_path)
        ped2_base = extract_ucsdped2_from_tar(raw_archive_path, extract_target)

    if not ped2_base:
        raise FileNotFoundError(f"UCSDped2 raw sequence directory could not be located in {extract_target}")

    # Convert Training sequences (Train001 - Train016)
    train_source_dir = os.path.join(ped2_base, "Train")
    train_seq_dirs = sorted([d for d in glob.glob(os.path.join(train_source_dir, "Train*")) if os.path.isdir(d)])

    converted_train_videos = []
    logger.info("Converting %d UCSDped2 training sequences...", len(train_seq_dirs))
    for seq in train_seq_dirs:
        seq_name = os.path.basename(seq)
        mp4_dest = os.path.join(train_out_dir, f"ucsd_{seq_name.lower()}.mp4")
        if not os.path.exists(mp4_dest):
            convert_image_sequence_to_mp4(seq, mp4_dest, fps=fps)
        converted_train_videos.append(mp4_dest)

    # Convert Testing sequences (Test001 - Test012)
    test_source_dir = os.path.join(ped2_base, "Test")
    test_seq_dirs = sorted([d for d in glob.glob(os.path.join(test_source_dir, "Test*")) if os.path.isdir(d) and not d.endswith("_gt")])

    converted_test_videos = []
    test_annotations = []

    logger.info("Converting %d UCSDped2 testing sequences...", len(test_seq_dirs))
    for seq in test_seq_dirs:
        seq_name = os.path.basename(seq)
        mp4_dest = os.path.join(test_out_dir, f"ucsd_{seq_name.lower()}.mp4")
        if not os.path.exists(mp4_dest):
            convert_image_sequence_to_mp4(seq, mp4_dest, fps=fps)
        converted_test_videos.append(mp4_dest)

        # Build ground truth metadata
        raw_gt_intervals = UCSD_PED2_GROUND_TRUTH_FRAMES.get(seq_name, [])
        time_intervals = [
            {
                "start_sec": round((item["start_frame"] - 1) / float(fps), 3),
                "end_sec": round(item["end_frame"] / float(fps), 3),
                "start_frame": item["start_frame"],
                "end_frame": item["end_frame"],
                "type": item["type"]
            }
            for item in raw_gt_intervals
        ]

        test_annotations.append({
            "sequence": seq_name,
            "video_path": mp4_dest,
            "fps": fps,
            "ground_truth_events": time_intervals
        })

    # Save structured ground truth annotations
    os.makedirs(os.path.dirname(os.path.abspath(annotations_path)), exist_ok=True)
    with open(annotations_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": "UCSDped2",
            "fps": fps,
            "total_train_videos": len(converted_train_videos),
            "total_test_videos": len(converted_test_videos),
            "annotations": test_annotations
        }, f, indent=2)

    logger.info("Saved UCSDped2 annotations to %s", annotations_path)

    return {
        "train_videos": converted_train_videos,
        "test_videos": converted_test_videos,
        "annotations_path": annotations_path
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download and prepare UCSD Pedestrian Anomaly Dataset (Ped2)")
    parser.add_argument("--fps", type=int, default=10, help="Output MP4 frames per second")
    args = parser.parse_args()
    prepare_ucsd_ped2_dataset(fps=args.fps)
