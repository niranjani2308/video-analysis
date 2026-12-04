"""SQLAlchemy database models and session management."""
import os
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_PATH = os.path.abspath(os.getenv("VIDEO_DB_PATH", "video_anomaly.db"))
DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_utc_now():
    return datetime.now(timezone.utc)


class VideoRecord(Base):
    __tablename__ = "videos"

    id = Column(String, primary_key=True, index=True)
    file_name = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    duration_sec = Column(Float, default=0.0)
    fps = Column(Float, default=0.0)
    status = Column(String, default="uploaded")  # uploaded, queued, processing, completed, failed, interrupted
    error_message = Column(Text, nullable=True)
    threshold_used = Column(Float, nullable=True)
    fps_throughput = Column(Float, nullable=True)
    created_at = Column(DateTime, default=get_utc_now)

    analysis = relationship("AnalysisRecord", uselist=False, cascade="all, delete-orphan")
    events = relationship("EventRecord", back_populates="video", cascade="all, delete-orphan")


class AnalysisRecord(Base):
    __tablename__ = "video_analysis"

    video_id = Column(String, ForeignKey("videos.id"), primary_key=True)
    model_type = Column(String, nullable=False)
    checkpoint_path = Column(String, nullable=False)
    timeline = Column(JSON, nullable=False)


class EventRecord(Base):
    __tablename__ = "events"

    id = Column(String, primary_key=True, index=True)
    video_id = Column(String, ForeignKey("videos.id"), nullable=False, index=True)
    start_sec = Column(Float, nullable=False)
    end_sec = Column(Float, nullable=False)
    duration_sec = Column(Float, nullable=False)
    peak_score = Column(Float, nullable=False)
    mean_score = Column(Float, nullable=False)
    peak_timestamp_sec = Column(Float, nullable=False)
    peak_frame_index = Column(Integer, nullable=False)
    evidence_frame_path = Column(String, nullable=False)
    review_status = Column(String, default="unreviewed")  # unreviewed, confirmed, false_alert, uncertain
    review_note = Column(Text, default="")
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)

    video = relationship("VideoRecord", back_populates="events")


def init_db():
    """Create database tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI database session dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
