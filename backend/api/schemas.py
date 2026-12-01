"""Pydantic request and response schemas."""
from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


class VideoUploadResponse(BaseModel):
    video_id: str
    file_name: str
    file_size_bytes: int
    duration_sec: float
    fps: float
    status: str
    created_at: datetime


class EventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    peak_score: float
    mean_score: float
    peak_timestamp_sec: float
    peak_frame_index: int
    evidence_frame_path: str
    review_status: str
    review_note: str
    updated_at: datetime


class VideoStatusResponse(BaseModel):
    video_id: str
    file_name: str
    status: str
    error_message: Optional[str] = None
    threshold_used: Optional[float] = None
    fps_throughput: Optional[float] = None
    total_events: int = 0
    created_at: datetime


class EventReviewRequest(BaseModel):
    review_status: str = Field(..., description="confirmed, false_alert, or uncertain")
    review_note: Optional[str] = ""


class HealthResponse(BaseModel):
    status: str
    model_checkpoint_available: bool
    database_connected: bool
    version: str
