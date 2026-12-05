"""Integration tests for FastAPI endpoints."""
import os
import io


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "model_checkpoint_available" in data


def test_upload_and_status_lifecycle(client, sample_normal_video):
    with open(sample_normal_video, "rb") as f:
        file_bytes = f.read()

    res = client.post(
        "/videos",
        files={"file": ("test_upload.mp4", io.BytesIO(file_bytes), "video/mp4")}
    )
    assert res.status_code == 201
    upload_data = res.json()
    video_id = upload_data["video_id"]
    assert upload_data["status"] == "uploaded"

    # Status check
    status_res = client.get(f"/videos/{video_id}/status")
    assert status_res.status_code == 200
    assert status_res.json()["video_id"] == video_id


def test_event_review_endpoint(client):
    import uuid
    from backend.src.api.db import SessionLocal, VideoRecord, EventRecord
    db = SessionLocal()
    vid = f"v_review_{uuid.uuid4().hex[:8]}"
    eid = f"e_review_{uuid.uuid4().hex[:8]}"

    v_rec = VideoRecord(id=vid, file_name="review_test.mp4", file_path="dummy.mp4", status="completed")
    e_rec = EventRecord(
        id=eid,
        video_id=vid,
        start_sec=1.0,
        end_sec=2.0,
        duration_sec=1.0,
        peak_score=0.8,
        mean_score=0.7,
        peak_timestamp_sec=1.5,
        peak_frame_index=15,
        evidence_frame_path="dummy.jpg",
        review_status="unreviewed"
    )
    db.add(v_rec)
    db.add(e_rec)
    db.commit()
    db.close()

    # PATCH review
    res = client.patch(
        f"/events/{eid}/review",
        json={"review_status": "confirmed", "review_note": "Confirmed equipment movement"}
    )
    assert res.status_code == 200
    data = res.json()
    assert data["review_status"] == "confirmed"
    assert data["review_note"] == "Confirmed equipment movement"

def test_shared_analysis_handles_failure_and_restart(client, sample_normal_video, monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient
    from pathlib import Path
    from uuid import uuid4

    import pytest

    from backend.src.api import analysis, main
    from backend.src.api.db import SessionLocal, VideoRecord
    from backend.src.engine.inference.event_detector import AnomalyEvent
    from frontend.src.api_client import VideoAPI

    event_ids = {model: f"{model}-{uuid4().hex}" for model in ("spatial", "temporal")}

    class TestPredictor:
        def __init__(self, checkpoint_path):
            self.model_type = "temporal" if checkpoint_path == "temporal.pt" else "spatial"

        def analyze_video(self, video_path, video_id):
            if self.model_type == "temporal":
                # A concurrent request cannot acquire the same video.
                assert analysis.run_analysis(video_id) is None
            evidence = Path(main.EVIDENCE_DIR) / f"{event_ids[self.model_type]}.jpg"
            evidence.write_bytes(b"test evidence")
            return SimpleNamespace(
                timeline=[{"timestamp_sec": 1, "score": self.model_type == "temporal"}],
                threshold_used=0.25 if self.model_type == "spatial" else 0.5,
                fps_throughput=10,
                metadata=SimpleNamespace(duration_sec=3, fps=5),
                events=[AnomalyEvent(event_ids[self.model_type], video_id, 1, 2, 1, 1, 1, 1, 5, str(evidence))],
            )

    monkeypatch.setattr(analysis, "VideoAnomalyPredictor", TestPredictor)
    monkeypatch.setattr(main, "DEFAULT_CHECKPOINT", sample_normal_video)
    with open(sample_normal_video, "rb") as video_file:
        upload = client.post("/videos", files={"file": ("shared.mp4", video_file, "video/mp4")})
    assert upload.status_code == 201
    queued_id = upload.json()["video_id"]
    assert client.get(f"/videos/{queued_id}/result").status_code == 404
    dashboard_api = VideoAPI(client)
    assert dashboard_api.request("GET", "/models")[0] == "spatial"
    with open(sample_normal_video, "rb") as video_file:
        video_id = dashboard_api.upload_and_analyze("dashboard.mp4", video_file, "spatial")
    assert dashboard_api.request("GET", f"/videos/{video_id}/status")["status"] == "completed"
    assert client.get(f"/videos/{video_id}/media").status_code == 200
    first = dashboard_api.request("GET", f"/videos/{video_id}/result")
    assert first["model_type"] == "spatial"
    assert [event["id"] for event in first["events"]] == [event_ids["spatial"]]

    analysis.run_analysis(video_id, "temporal.pt")
    latest = client.get(f"/videos/{video_id}/result").json()
    with SessionLocal() as db:
        dashboard = analysis.load_video_result(db, video_id)
        assert latest["model_type"] == dashboard.analysis.model_type == "temporal"
        assert latest["timeline"] == dashboard.analysis.timeline
        assert latest["threshold_used"] == dashboard.threshold_used == 0.5
        assert [event["id"] for event in latest["events"]] == [event.id for event in dashboard.events] == [event_ids["temporal"]]

    event_id = latest["events"][0]["id"]
    assert client.get(f"/events/{event_id}/evidence").content == b"test evidence"
    dashboard_api.review(event_id, "confirmed", "Reviewed through FastAPI")
    latest = dashboard_api.request("GET", f"/videos/{video_id}/result")
    assert latest["events"][0]["review_status"] == "confirmed"
    assert latest["events"][0]["review_note"] == "Reviewed through FastAPI"

    def fail(**kwargs):
        raise RuntimeError("Checkpoint unavailable")

    monkeypatch.setattr(analysis, "VideoAnomalyPredictor", fail)
    with pytest.raises(RuntimeError, match="Checkpoint unavailable"):
        analysis.run_analysis(video_id, "missing.pt")
    assert client.get(f"/videos/{video_id}/status").json()["status"] == "failed"
    assert client.get(f"/videos/{video_id}/result").json() == latest


    with SessionLocal.begin() as db:
        db.get(VideoRecord, queued_id).status = "queued"
        db.get(VideoRecord, video_id).status = "processing"

    monkeypatch.setattr(analysis, "VideoAnomalyPredictor", TestPredictor)
    with TestClient(main.app) as restarted:
        for interrupted_id in (queued_id, video_id):
            status = restarted.get(f"/videos/{interrupted_id}/status").json()
            assert status["status"] == "interrupted"
            assert "retry" in status["error_message"]
        assert restarted.get(f"/videos/{queued_id}/result").status_code == 404
        assert restarted.get(f"/videos/{video_id}/result").json() == latest
        assert restarted.post(f"/videos/{video_id}/analyze").status_code == 202
        status = restarted.get(f"/videos/{video_id}/status").json()
        assert status["status"] == "completed"
        assert status["error_message"] is None


def test_motion_profile_runs_through_api_without_neural_checkpoint(client, sample_normal_video):
    from backend.src.api.analysis import load_motion_settings
    from frontend.src.api_client import VideoAPI

    dashboard = VideoAPI(client)
    profile = "motion_ped2"
    assert profile in dashboard.request("GET", "/models")
    with open(sample_normal_video, "rb") as source:
        video_id = dashboard.upload_and_analyze("motion.mp4", source, profile)
    assert dashboard.request("GET", f"/videos/{video_id}/status")["status"] == "completed"
    result = dashboard.request("GET", f"/videos/{video_id}/result")
    assert result["model_type"] == f"FrameDifference ({profile})"
    assert result["threshold_used"] == load_motion_settings()["thresholds"][profile]
    assert result["timeline"]
    assert not result["timeline"][0]["is_anomaly"]
    flags = [frame["is_anomaly"] for frame in result["timeline"]]
    padded = [False, *flags, False]
    assert all(not flag or padded[index] or padded[index + 2] for index, flag in enumerate(flags))
