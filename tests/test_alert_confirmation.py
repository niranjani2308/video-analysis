"""Regression checks for consecutive-frame confirmation."""
import pytest

from backend.src.engine.inference.alert_confirmation import confirm_frame_runs
from backend.src.engine.inference.anomaly_scorer import FrameScore


@pytest.mark.parametrize("required, expected", [
    (1, [True, False, True, True, False, True, True, True]),
    (2, [False, False, True, True, False, True, True, True]),
    (3, [False, False, False, False, False, True, True, True]),
])
def test_confirmation_keeps_runs_and_original_scores(required, expected):
    flags = [True, False, True, True, False, True, True, True]
    scores = [FrameScore(i, i, i / 5, i * 0.01, flag) for i, flag in enumerate(flags)]

    confirmed = confirm_frame_runs(scores, required)

    assert [frame.is_anomaly for frame in confirmed] == expected
    assert [frame.is_anomaly for frame in scores] == flags
    assert [frame.score for frame in confirmed] == [frame.score for frame in scores]


def test_confirmation_empty_and_invalid_requirement():
    assert confirm_frame_runs([]) == []
    with pytest.raises(ValueError, match="positive"):
        confirm_frame_runs([], 0)
