"""Synthetic video generation for reproducible offline testing and validation."""
import os
import math
from typing import Tuple, List, Optional
import cv2
import numpy as np

from backend.src.engine.utils.logger import get_logger

logger = get_logger("synthetic_generator")


def create_synthetic_video(
    output_path: str,
    duration_sec: float = 4.0,
    fps: int = 15,
    resolution: Tuple[int, int] = (128, 128),  # width, height
    anomaly_window: Optional[Tuple[float, float]] = None,
    anomaly_type: str = "fast_erratic_motion"  # "fast_erratic_motion", "color_flash", "box_intruder"
) -> Tuple[str, List[dict]]:
    """
    Generate a deterministic synthetic video clip.
    Normal pattern: Smooth, slow circular movement of a green circle on dark gray background.
    Anomaly pattern: Sudden high-speed jerky motion, color inversion, or red intruder box.
    Returns:
        output_path: Path to written MP4 file.
        ground_truth_events: List of annotated ground truth event dicts [{'start_sec': ..., 'end_sec': ...}].
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    width, height = resolution
    total_frames = int(duration_sec * fps)

    # Use MP4V codec compatible with OpenCV on Windows/Linux
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))
    if not out.isOpened():
        # Fallback to MJPG / avi if mp4v fails
        if output_path.endswith(".mp4"):
            fallback_path = output_path.replace(".mp4", ".avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            out = cv2.VideoWriter(fallback_path, fourcc, float(fps), (width, height))
            output_path = fallback_path

    ground_truth_events = []
    if anomaly_window:
        ground_truth_events.append({
            "start_sec": anomaly_window[0],
            "end_sec": anomaly_window[1],
            "type": anomaly_type
        })

    center_x = width // 2
    center_y = height // 2
    orbit_radius = min(width, height) // 3

    for frame_idx in range(total_frames):
        t_sec = frame_idx / fps
        is_anomalous = False
        if anomaly_window and (anomaly_window[0] <= t_sec <= anomaly_window[1]):
            is_anomalous = True

        # Background base: dark gradient
        frame = np.full((height, width, 3), 30, dtype=np.uint8)

        if not is_anomalous:
            # Normal: smooth slow circular motion (1 cycle every 4 seconds)
            angle = (2.0 * math.pi * t_sec) / 4.0
            x = int(center_x + orbit_radius * math.cos(angle))
            y = int(center_y + orbit_radius * math.sin(angle))
            # Normal object: smooth green disk
            cv2.circle(frame, (x, y), 10, (40, 200, 40), -1)
        else:
            if anomaly_type == "color_flash":
                # Glitch / flash
                frame[:] = (180, 20, 20)
            elif anomaly_type == "box_intruder":
                # High contrast red jagged box across center
                cv2.rectangle(frame, (center_x - 20, center_y - 20), (center_x + 20, center_y + 20), (20, 20, 220), -1)
            else:
                # Fast erratic motion (high frequency oscillation + red color)
                fast_angle = 12.0 * math.pi * t_sec
                x = int(center_x + (orbit_radius * 1.2) * math.cos(fast_angle))
                y = int(center_y + (orbit_radius * 0.8) * math.sin(fast_angle * 1.5))
                cv2.circle(frame, (x, y), 16, (20, 30, 230), -1)

        out.write(frame)

    out.release()
    logger.info("Generated synthetic video %s (duration: %.1fs, anomalous: %s)", os.path.basename(output_path), duration_sec, is_anomalous)
    return output_path, ground_truth_events
