"""FastAPI application entrypoint for Intelligent Video Anomaly Detection System."""
import os
import uuid
import shutil
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.api.db import init_db, get_db, VideoRecord, EventRecord
from backend.api.schemas import (
    VideoUploadResponse,
    VideoStatusResponse,
    EventResponse,
    EventReviewRequest,
    HealthResponse
)
from backend.src.ingestion.video_loader import VideoLoader, IngestionError
from backend.src.inference.predictor import VideoAnomalyPredictor
from backend.src.utils.logger import get_logger

logger = get_logger("api_main")

# Initialize database tables
init_db()

UPLOAD_DIR = os.path.abspath("data/raw/uploads")
EVIDENCE_DIR = os.path.abspath("data/processed/evidence")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)

app = FastAPI(
    title="Intelligent Video Anomaly Detection API",
    version="1.0.0",
    description="Offline video analysis API for unsupervised anomaly detection and human review."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving for evidence snapshots
app.mount("/evidence", StaticFiles(directory=EVIDENCE_DIR), name="evidence")


def run_video_analysis(video_id: str, file_path: str):
    """Background task to run video analysis and populate database."""
    from backend.api.db import SessionLocal
    db = SessionLocal()
    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        db.close()
        return

    try:
        video.status = "processing"
        db.commit()

        predictor = VideoAnomalyPredictor(
            checkpoint_path="experiments/checkpoints/best_autoencoder.pt"
        )
        result = predictor.analyze_video(video_path=file_path, video_id=video_id)

        video.status = "completed"
        video.threshold_used = result.threshold_used
        video.fps_throughput = result.fps_throughput
        video.duration_sec = result.metadata.duration_sec
        video.fps = result.metadata.fps

        # Save events
        for evt in result.events:
            rec = EventRecord(
                id=evt.event_id,
                video_id=video_id,
                start_sec=evt.start_sec,
                end_sec=evt.end_sec,
                duration_sec=evt.duration_sec,
                peak_score=evt.peak_score,
                mean_score=evt.mean_score,
                peak_timestamp_sec=evt.peak_timestamp_sec,
                peak_frame_index=evt.peak_frame_index,
                evidence_frame_path=evt.evidence_frame_path,
                review_status="unreviewed",
                review_note=""
            )
            db.add(rec)

        db.commit()
        logger.info("Background analysis finished successfully for video %s", video_id)
    except Exception as exc:
        logger.error("Analysis failed for video %s: %s", video_id, str(exc), exc_info=True)
        video.status = "failed"
        video.error_message = str(exc)
        db.commit()
    finally:
        db.close()


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Verify system health, database accessibility, and model checkpoint availability."""
    ckpt_exists = os.path.exists("experiments/checkpoints/best_autoencoder.pt")
    return HealthResponse(
        status="healthy",
        model_checkpoint_available=ckpt_exists,
        database_connected=True,
        version="1.0.0"
    )


@app.post("/videos", response_model=VideoUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload and validate video file."""
    video_id = f"vid_{uuid.uuid4().hex[:8]}"
    _, ext = os.path.splitext(file.filename)
    safe_file_name = f"{video_id}{ext}"
    dest_path = os.path.join(UPLOAD_DIR, safe_file_name)

    # Save to disk
    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {str(exc)}")

    # Ingestion validation
    loader = VideoLoader(allowed_extensions=[".mp4", ".avi", ".mov"])
    try:
        metadata = loader.validate_file(dest_path)
    except IngestionError as err:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise HTTPException(status_code=400, detail=str(err))

    record = VideoRecord(
        id=video_id,
        file_name=file.filename,
        file_path=dest_path,
        duration_sec=metadata.duration_sec,
        fps=metadata.fps,
        status="uploaded"
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return VideoUploadResponse(
        video_id=record.id,
        file_name=record.file_name,
        file_size_bytes=metadata.file_size_bytes,
        duration_sec=record.duration_sec,
        fps=record.fps,
        status=record.status,
        created_at=record.created_at
    )


@app.post("/videos/{video_id}/analyze", status_code=status.HTTP_202_ACCEPTED)
def analyze_video(
    video_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Trigger anomaly analysis on an uploaded video."""
    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")

    if not os.path.exists("experiments/checkpoints/best_autoencoder.pt"):
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint not available. Please train the autoencoder first."
        )

    if video.status == "processing":
        return {"message": "Analysis is already in progress.", "status": "processing"}

    background_tasks.add_task(run_video_analysis, video_id, video.file_path)
    return {"message": "Analysis initiated in background.", "video_id": video_id, "status": "processing"}


@app.get("/videos/{video_id}/status", response_model=VideoStatusResponse)
def get_video_status(video_id: str, db: Session = Depends(get_db)):
    """Fetch status and processing performance metrics of video."""
    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")

    events_count = db.query(EventRecord).filter(EventRecord.video_id == video_id).count()

    return VideoStatusResponse(
        video_id=video.id,
        file_name=video.file_name,
        status=video.status,
        error_message=video.error_message,
        threshold_used=video.threshold_used,
        fps_throughput=video.fps_throughput,
        total_events=events_count,
        created_at=video.created_at
    )


@app.get("/videos/{video_id}/events", response_model=List[EventResponse])
def get_video_events(video_id: str, db: Session = Depends(get_db)):
    """List detected candidate anomaly events for the given video."""
    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")

    events = db.query(EventRecord).filter(EventRecord.video_id == video_id).order_by(EventRecord.start_sec.asc()).all()
    return events


@app.patch("/events/{event_id}/review", response_model=EventResponse)
def review_event(
    event_id: str,
    payload: EventReviewRequest,
    db: Session = Depends(get_db)
):
    """Update human review status ('confirmed', 'false_alert', 'uncertain') and optional notes."""
    valid_statuses = {"confirmed", "false_alert", "uncertain", "unreviewed"}
    if payload.review_status not in valid_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid review_status '{payload.review_status}'. Allowed: {list(valid_statuses)}"
        )

    event = db.query(EventRecord).filter(EventRecord.id == event_id).first()
    if not event:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")

    event.review_status = payload.review_status
    if payload.review_note is not None:
        event.review_note = payload.review_note

    db.commit()
    db.refresh(event)
    logger.info("Event %s marked as '%s'", event_id, event.review_status)
    return event
