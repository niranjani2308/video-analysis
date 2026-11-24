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
    from deployment.api.db import SessionLocal, VideoRecord, EventRecord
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
