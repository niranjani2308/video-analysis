"""Unit tests for UCSD benchmark dataset converter and annotations."""
import os
import cv2
import numpy as np
from backend.src.engine.datasets.ucsd_benchmark import (
    convert_image_sequence_to_mp4,
    UCSD_PED2_GROUND_TRUTH_FRAMES
)


def test_convert_image_sequence_to_mp4(temp_dir):
    seq_dir = os.path.join(temp_dir, "seq_01")
    os.makedirs(seq_dir, exist_ok=True)

    # Write 10 test frames
    for i in range(10):
        img = np.full((120, 160, 3), i * 20, dtype=np.uint8)
        cv2.imwrite(os.path.join(seq_dir, f"{i:03d}.tif"), img)

    out_mp4 = os.path.join(temp_dir, "seq_01.mp4")
    res = convert_image_sequence_to_mp4(seq_dir, out_mp4, fps=10, file_pattern="*.tif")

    assert res is not None
    assert os.path.exists(out_mp4)
    assert os.path.getsize(out_mp4) > 0

    cap = cv2.VideoCapture(out_mp4)
    assert cap.isOpened()
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert count == 10


def test_ucsd_ground_truth_metadata_coverage():
    # Verify all 12 test sequences have official ground truth frame intervals
    assert len(UCSD_PED2_GROUND_TRUTH_FRAMES) == 12
    for seq_id, intervals in UCSD_PED2_GROUND_TRUTH_FRAMES.items():
        assert seq_id.startswith("Test")
        assert len(intervals) > 0
        for item in intervals:
            assert "start_frame" in item
            assert "end_frame" in item
            assert item["start_frame"] < item["end_frame"]
            assert item["start_frame"] >= 1
            assert item["end_frame"] <= 180
