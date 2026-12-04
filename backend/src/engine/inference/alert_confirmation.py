"""Confirm a run of high frame scores before creating alert candidates."""
from dataclasses import replace

from backend.src.engine.inference.anomaly_scorer import FrameScore


def confirm_frame_runs(scores: list[FrameScore], required_frames: int = 2) -> list[FrameScore]:
    """Keep flagged runs with enough consecutive samples, including their onset."""
    if required_frames < 1:
        raise ValueError("required_frames must be positive")
    confirmed = list(scores)
    run_start = 0
    for index in range(len(scores) + 1):
        if index < len(scores) and scores[index].is_anomaly:
            continue
        if index - run_start < required_frames:
            for idx in range(run_start, index):
                confirmed[idx] = replace(scores[idx], is_anomaly=False)
        run_start = index + 1
    return confirmed
