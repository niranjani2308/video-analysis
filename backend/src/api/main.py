"""FastAPI application entrypoint for Intelligent Video Anomaly Detection System."""
import os
import uuid
import shutil
import json
import subprocess
from contextlib import asynccontextmanager
from typing import List
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.src.api.db import init_db, get_db, VideoRecord, EventRecord
from backend.src.api.schemas import (
    VideoUploadResponse,
    VideoStatusResponse,
    EventResponse,
    EventReviewRequest,
    HealthResponse,
    VideoAnalysisResponse,
    AnalysisRequest,
    VideoSummary,
)
from backend.src.engine.ingestion.video_loader import VideoLoader, IngestionError
from backend.src.api.analysis import (
    DEFAULT_CHECKPOINT, MOTION_CONFIG, load_motion_settings, load_video_result, recover_interrupted_analyses, run_analysis,
    load_activity_observations,
)
from backend.src.engine.utils.logger import get_logger
from backend.src.api.event_media import evidence_media, playback_media

logger = get_logger("api_main")

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    recovered = recover_interrupted_analyses()
    if recovered:
        logger.info("Marked %s unfinished analyses as interrupted", recovered)
    yield

UPLOAD_DIR = os.path.abspath("data/raw/uploads")
EVIDENCE_DIR = os.path.abspath("data/processed/evidence")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EVIDENCE_DIR, exist_ok=True)

app = FastAPI(
    title="Intelligent Video Anomaly Detection API",
    version="1.0.0",
    lifespan=lifespan,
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


def model_checkpoints():
    return {
        "spatial": DEFAULT_CHECKPOINT,
        "temporal": "experiments/checkpoints/best_conv_lstm.pt",
        "spatial_two_scene": "experiments/checkpoints/ucsd_two_scene/best_autoencoder.pt",
    }


def run_video_analysis(video_id: str, checkpoint_path: str, motion_profile: str | None = None,
                       threshold: float | None = None):
    try:
        if threshold is None:
            run_analysis(video_id, checkpoint_path, motion_profile=motion_profile)
        else:
            run_analysis(video_id, checkpoint_path, motion_profile=motion_profile, threshold=threshold)
    except Exception:
        logger.exception("Analysis failed for video %s", video_id)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Verify system health, database accessibility, and model checkpoint availability."""
    ckpt_exists = os.path.exists(DEFAULT_CHECKPOINT)
    return HealthResponse(
        status="healthy",
        model_checkpoint_available=ckpt_exists,
        database_connected=True,
        version="1.0.0"
    )


@app.get("/models")
def list_models():
    available = [model for model, path in model_checkpoints().items() if os.path.isfile(path)]
    return available + list(load_motion_settings()["thresholds"])


@app.get("/videos", response_model=list[VideoSummary])
def list_videos(db: Session = Depends(get_db)):
    return db.query(VideoRecord).order_by(VideoRecord.created_at.desc()).all()


@app.get("/videos/{video_id}/media")
def video_media(video_id: str, db: Session = Depends(get_db)):
    video = db.get(VideoRecord, video_id)
    if video is None or not Path(video.file_path).is_file():
        raise HTTPException(status_code=404, detail="Video file is unavailable.")
    return FileResponse(video.file_path)


@app.get("/events/{event_id}/evidence")
def event_evidence(event_id: str, db: Session = Depends(get_db)):
    event = db.get(EventRecord, event_id)
    if event is None or not Path(event.evidence_frame_path).is_file():
        raise HTTPException(status_code=404, detail="Evidence image is unavailable.")
    return FileResponse(event.evidence_frame_path, media_type="image/jpeg")


@app.get("/videos/{video_id}/playback")
def compatible_video(video_id: str, db: Session = Depends(get_db)):
    video = db.get(VideoRecord, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video file is unavailable.")
    try:
        return FileResponse(playback_media(video), media_type="video/mp4")
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        logger.warning("Could not prepare playback for %s: %s", video_id, error)
        raise HTTPException(status_code=503, detail="Browser-compatible playback is unavailable.") from error


@app.get("/events/{event_id}/media/{kind}")
def original_event_media(event_id: str, kind: str, download: bool = False, db: Session = Depends(get_db)):
    event = db.get(EventRecord, event_id)
    if event is None or kind not in ("frame", "clip"):
        raise HTTPException(status_code=404, detail="Event evidence is unavailable.")
    try:
        path = evidence_media(event, clip=kind == "clip")
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        logger.warning("Could not extract evidence for %s: %s", event_id, error)
        raise HTTPException(status_code=503, detail="Could not extract evidence from this recording.") from error
    return FileResponse(path, media_type="video/mp4" if kind == "clip" else "image/jpeg",
                        filename=path.name if download else None)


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
    payload: AnalysisRequest | None = None,
    db: Session = Depends(get_db)
):
    """Trigger anomaly analysis on an uploaded video."""
    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")

    model_name = payload.model if payload else next(
        (key for key, path in model_checkpoints().items() if Path(path).is_file()), "spatial"
    )
    motion_profile = model_name if model_name in load_motion_settings()["thresholds"] else None
    checkpoint_path = str(MOTION_CONFIG) if motion_profile else model_checkpoints().get(model_name)
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise HTTPException(
            status_code=503,
            detail="The selected model or its calibration settings are unavailable."
        )

    claimed = db.execute(
        update(VideoRecord)
        .where(VideoRecord.id == video_id, VideoRecord.status.not_in(("queued", "processing")))
        .values(status="queued", error_message=None)
    )
    db.commit()
    if not claimed.rowcount:
        return {"message": "Analysis is already in progress.", "status": "processing"}

    if payload is not None and payload.threshold is not None:
        background_tasks.add_task(run_video_analysis, video_id, checkpoint_path, motion_profile, payload.threshold)
    else:
        background_tasks.add_task(run_video_analysis, video_id, checkpoint_path, motion_profile)
    return {"message": "Analysis initiated in background.", "video_id": video_id, "status": "processing"}


@app.post("/videos/{video_id}/runs", status_code=202)
def reanalyze_video(video_id: str, background_tasks: BackgroundTasks,
                    payload: AnalysisRequest | None = None, db: Session = Depends(get_db)):
    original = db.get(VideoRecord, video_id)
    if original is None or not Path(original.file_path).is_file():
        raise HTTPException(status_code=404, detail="The original video is unavailable.")
    record = VideoRecord(id=f"vid_{uuid.uuid4().hex}", file_name=original.file_name,
                         file_path=original.file_path, duration_sec=original.duration_sec,
                         fps=original.fps, status="uploaded")
    db.add(record)
    db.flush()
    result = analyze_video(record.id, background_tasks, payload, db)
    return result


@app.get("/evaluation/reports")
def evaluation_reports():
    return sorted(path.name for path in Path("experiments/results").glob("*.json"))


@app.get("/evaluation/reports/{name}")
def evaluation_report(name: str):
    path = next((path for path in Path("experiments/results").glob("*.json") if path.name == name), None)
    if path is None:
        raise HTTPException(status_code=404, detail="Report unavailable.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sample_files():
    folders = ("benchmark_test", "ucsd_ped1/test", "ucsd_ped2/test")
    return {f"{folder.replace('/', '-')}-{path.name}": path
            for folder in folders for path in Path("data/raw", folder).glob("*.mp4")}


@app.get("/evaluation/samples")
def evaluation_samples():
    return list(sample_files())


@app.get("/evaluation/samples/{name}")
def evaluation_sample(name: str):
    path = sample_files().get(name)
    if path is None:
        raise HTTPException(status_code=404, detail="Sample unavailable.")
    return FileResponse(path, media_type="video/mp4")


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
        duration_sec=video.duration_sec,
        fps=video.fps,
        media_available=Path(video.file_path).is_file(),
        threshold_used=video.threshold_used,
        fps_throughput=video.fps_throughput,
        total_events=events_count,
        created_at=video.created_at
    )


@app.get("/videos/{video_id}/result", response_model=VideoAnalysisResponse)
def get_video_result(video_id: str, db: Session = Depends(get_db)):
    """Fetch the latest successful result as one snapshot."""
    video = load_video_result(db, video_id)
    if video is None or video.analysis is None:
        raise HTTPException(status_code=404, detail="No saved analysis result found.")
    return VideoAnalysisResponse(
        video_id=video_id,
        model_type=video.analysis.model_type,
        checkpoint_path=video.analysis.checkpoint_path,
        threshold_used=video.threshold_used,
        timeline=video.analysis.timeline,
        events=sorted(video.events, key=lambda event: event.start_sec),
        activity_observations=load_activity_observations(video.file_path),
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


workspace_dist = Path("frontend/web/dist")
if (workspace_dist / "index.html").is_file():
    app.mount("/workspace", StaticFiles(directory=workspace_dist, html=True), name="workspace")
