"""Generate and retain evidence against the original uploaded video."""

import math
import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import cv2


def _ffmpeg() -> str:
    bundled = Path("data/processed/tools/ffmpeg.exe")
    executable = os.getenv("VIDEO_FFMPEG_PATH") or shutil.which("ffmpeg") or (
        str(bundled.resolve()) if bundled.is_file() else None
    )
    if not executable:
        raise RuntimeError("FFmpeg is required to export video.")
    return executable


def playback_media(video) -> Path:
    """Retain a browser-compatible copy with the source playback timing."""
    source = Path(video.file_path)
    if not source.is_file():
        raise FileNotFoundError("The original video is unavailable.")
    directory = Path("data/processed/playback")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{video.id}.mp4"
    if destination.is_file():
        return destination
    temporary = directory / f"{video.id}-{uuid4().hex}.mp4"
    try:
        subprocess.run(
            [_ffmpeg(), "-nostdin", "-v", "error", "-i", str(source.resolve()), "-map", "0:v:0",
             "-map", "0:a:0?", "-c:v", "libx264", "-c:a", "aac", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(temporary)],
            capture_output=True, check=True, timeout=240,
        )
        temporary.replace(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def evidence_media(event, *, clip: bool) -> Path:
    video = event.video
    source = Path(video.file_path)
    if not source.is_file():
        raise FileNotFoundError("The original video is unavailable.")
    if not event.id.isascii() or not event.id.replace("_", "").isalnum():
        raise ValueError("Invalid event identifier.")
    directory = Path("data/processed/event_media")
    directory.mkdir(parents=True, exist_ok=True)
    suffix = ".mp4" if clip else ".jpg"
    destination = directory / f"{event.id}{suffix}"
    if destination.is_file():
        return destination
    temporary = directory / f"{event.id}-{uuid4().hex}{suffix}"
    try:
        if clip:
            start, end = event.start_sec, min(event.end_sec, video.duration_sec)
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError("The saved event has no playable interval.")
            subprocess.run(
                [_ffmpeg(), "-nostdin", "-v", "error", "-ss", str(start), "-i", str(source.resolve()),
                 "-t", str(end - start), "-map", "0:v:0", "-an", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)],
                capture_output=True, check=True, timeout=180,
            )
        else:
            capture = cv2.VideoCapture(str(source.resolve()))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, event.peak_frame_index)
                ok, frame = capture.read()
            finally:
                capture.release()
            if not ok or not cv2.imwrite(str(temporary), frame):
                raise RuntimeError("The evidence frame could not be decoded.")
        temporary.replace(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)
