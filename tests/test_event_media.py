from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from backend.src.api.event_media import evidence_media


def test_original_evidence_and_cached_clip(tmp_path, monkeypatch, sample_anomalous_video):
    project = Path.cwd()
    ffmpeg = project / "data/processed/tools/ffmpeg.exe"
    if ffmpeg.is_file():
        monkeypatch.setenv("VIDEO_FFMPEG_PATH", str(ffmpeg))
    monkeypatch.chdir(tmp_path)
    event = SimpleNamespace(
        id="evt_evidence", start_sec=0.5, end_sec=1.5, peak_frame_index=9,
        video=SimpleNamespace(file_path=sample_anomalous_video, duration_sec=2.0),
    )
    frame = evidence_media(event, clip=False)
    assert cv2.imread(str(frame)) is not None
    try:
        clip = evidence_media(event, clip=True)
    except RuntimeError as error:
        if "FFmpeg is required" in str(error):
            pytest.skip(str(error))
        raise
    capture = cv2.VideoCapture(str(clip))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS) == pytest.approx(1, abs=0.1)
    finally:
        capture.release()
    assert evidence_media(event, clip=True) == clip
