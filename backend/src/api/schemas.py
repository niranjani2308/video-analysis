"""Pydantic request and response schemas."""
from typing import Literal, Optional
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
    duration_sec: float = 0
    fps: float = 0
    media_available: bool = False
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


class ActivityObservation(BaseModel):
    times_sec: list[float]
    activity: str
    description: str


class VideoAnalysisResponse(BaseModel):
    video_id: str
    model_type: str
    checkpoint_path: str
    threshold_used: float
    timeline: list[dict]
    events: list[EventResponse]
    activity_observations: list[ActivityObservation]



class AnalysisRequest(BaseModel):
    model: Literal["spatial", "temporal", "spatial_two_scene", "motion_ped1", "motion_ped2", "motion_avenue"] = "spatial"
    threshold: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class VideoSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    file_name: str
    status: str
    duration_sec: float
    created_at: datetime
