"""Shared local analysis workflow for FastAPI and Streamlit."""
import json
import hashlib
from pathlib import Path

from sqlalchemy import update
from sqlalchemy.orm import joinedload

from backend.src.api.db import AnalysisRecord, EventRecord, SessionLocal, VideoRecord
from backend.src.engine.inference.predictor import VideoAnomalyPredictor

DEFAULT_CHECKPOINT = "experiments/checkpoints/best_autoencoder.pt"
MOTION_CONFIG = Path("configs/motion_alerts.json")
ACTIVITY_REVIEWS = Path("configs/reviewed_video_activities.json")


def load_activity_observations(video_path):
    """Return sampled observations only for the exact reviewed recording."""
    try:
        reviews = json.loads(ACTIVITY_REVIEWS.read_text(encoding="utf-8"))
        path = Path(video_path)
        if not any(review["file_size"] == path.stat().st_size for review in reviews.values()):
            return []
        with path.open("rb") as video:
            digest = hashlib.file_digest(video, "sha256").hexdigest()
    except OSError:
        return []
    return reviews.get(digest, {}).get("observations", [])


def load_motion_settings():
    if MOTION_CONFIG.is_file():
        return json.loads(MOTION_CONFIG.read_text(encoding="utf-8"))
    return {"thresholds": {}}



def recover_interrupted_analyses():
    """Release unfinished jobs after the local API process restarts."""
    with SessionLocal.begin() as db:
        recovered = db.execute(
            update(VideoRecord)
            .where(VideoRecord.status.in_(("queued", "processing")))
            .values(
                status="interrupted",
                error_message="The API stopped before analysis finished. Run analysis again to retry.",
            )
        )
        return recovered.rowcount


def load_video_result(db, video_id):
    """Read the latest saved timeline and its events from one database snapshot."""
    return (
        db.query(VideoRecord)
        .options(joinedload(VideoRecord.analysis), joinedload(VideoRecord.events))
        .filter(VideoRecord.id == video_id)
        .one_or_none()
    )


def run_analysis(video_id, checkpoint_path=DEFAULT_CHECKPOINT, *, motion_profile=None, threshold=None):
    with SessionLocal() as db:
        # Claim the video atomically before starting background inference.
        claimed = db.execute(
            update(VideoRecord)
            .where(VideoRecord.id == video_id, VideoRecord.status != "processing")
            .values(status="processing", error_message=None)
        )
        db.commit()
        if not claimed.rowcount:
            return None

        try:
            video = db.get(VideoRecord, video_id)
            if motion_profile is None:
                options = {} if threshold is None else {"threshold_override": threshold}
                predictor = VideoAnomalyPredictor(checkpoint_path=checkpoint_path, **options)
            else:
                settings = load_motion_settings()
                predictor = VideoAnomalyPredictor(
                    motion_profile=motion_profile,
                    threshold_override=threshold if threshold is not None else settings["thresholds"][motion_profile],
                    confirmation_frames=settings["confirmation_frames"],
                )
            result = predictor.analyze_video(video_path=video.file_path, video_id=video_id)

            # Publish the latest result in one transaction.
            video.status = "completed"
            video.threshold_used = result.threshold_used
            video.fps_throughput = result.fps_throughput
            video.duration_sec = result.metadata.duration_sec
            video.fps = result.metadata.fps
            db.merge(AnalysisRecord(
                video_id=video_id,
                model_type=predictor.model_type,
                checkpoint_path=str(checkpoint_path),
                timeline=result.timeline,
            ))
            db.query(EventRecord).filter_by(video_id=video_id).delete()
            for event in result.events:
                fields = event.to_dict()
                fields["id"] = fields.pop("event_id")
                db.add(EventRecord(**fields))
            db.commit()
            return result
        except Exception as exc:
            db.rollback()
            db.execute(
                update(VideoRecord).where(VideoRecord.id == video_id)
                .values(status="failed", error_message=str(exc))
            )
            db.commit()
            raise
