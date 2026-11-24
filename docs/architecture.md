# System Architecture

## Component Overview
```
Video File Upload
      │
      ▼
Video Loader & Ingestion Validation
      │ (Format, Size, Duration, Decodability)
      ▼
Frame Extractor & Preprocessor
      │ (5 FPS Downsampling, 128x128 Resize, Millisecond Timestamp Tracking)
      ▼
ConvAutoencoder Inference Engine
      │ (Reconstruction Error Computation)
      ▼
Anomaly Scorer & Event Detector
      │ (Thresholding, Gap Merging, Peak Evidence Frame Capture)
      ▼
SQLite Metadata Storage (SQLAlchemy ORM)
      │
      ├──────────────────────────────┐
      ▼                              ▼
FastAPI REST Service           Streamlit Interactive Dashboard
  - POST /videos                 - Video Playback
  - POST /videos/{id}/analyze    - Interactive Plotly Timeline
  - GET  /videos/{id}/status     - Candidate Event Cards
  - GET  /videos/{id}/events     - Evidence Frame Snapshot Viewer
  - PATCH /events/{id}/review    - Human Review Decisions (Confirmed/False Alert/Uncertain)
  - GET  /health                 - JSON / CSV Metadata Export
```

## Privacy & Security Architecture
- **Offline & Local by Default**: All models run locally on CPU/GPU without external network calls or cloud API dependencies.
- **No Person Profiling**: The system performs appearance and motion pattern deviation detection; no biometric identity recognition or facial identification is implemented.
- **Human-in-the-Loop Review**: Anomalies represent statistical deviations and are categorized as candidate alerts requiring human confirmation.
