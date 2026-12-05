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
Video Inference Engine (spatial or temporal checkpoint)
      │ (Reconstruction Error Computation)
      ▼
Anomaly Scorer & Event Detector
      │ (Thresholding, Gap Merging, Peak Evidence Frame Capture)
      ▼
Shared analysis service and SQLite result storage
      │
      ├──────────────────────────────┐
      ▼                              ▼
FastAPI REST Service           Streamlit Interactive Dashboard
  - POST /videos                 - Video Playback
  - POST /videos/{id}/analyze    - Interactive Plotly Timeline
  - GET  /videos/{id}/status     - Candidate Event Cards
  - GET  /videos/{id}/result     - Evidence Frame Snapshot Viewer
  - GET  /videos/{id}/events     - Benchmark Results
  - PATCH /events/{id}/review    - Human Review Decisions (Confirmed/False Alert/Uncertain)
  - GET  /health                 - JSON / CSV Metadata Export
```

## Privacy & Security Architecture
- **Offline & Local by Default**: All models run locally on CPU/GPU without external network calls or cloud API dependencies.
- **No Person Profiling**: The system performs appearance and motion pattern deviation detection; no biometric identity recognition or facial identification is implemented.
- **Human-in-the-Loop Review**: Anomalies represent statistical deviations and are categorized as candidate alerts requiring human confirmation.


## Reference projects

| Reference | How it works | What we use from the reference |
| --- | --- | --- |
| MNAD | Keeps training and evaluation as separate entry points, with a model folder. The model learns examples of normal patterns in a memory bank and uses them during reconstruction or future-frame prediction. | Keep separate commands for training and held-out evaluation. Our engine uses frame reconstruction and ConvLSTM sequence reconstruction, with frame differencing as a reference. [MNAD repository](https://github.com/cvlab-yonsei/MNAD) |
| Masked 3D ConvAE | Uses a 3D convolutional autoencoder with masked input and evaluates on UCSD Ped2. It also provides a Streamlit interface. | Keep time-aware scoring as an option and show the saved benchmark in the dashboard. Our ConvLSTM learns temporal context with recurrent convolutional layers. [Masked 3D ConvAE repository](https://github.com/SooryaKiranKakkarayil/Video-Anomaly-Detection) |
| Anomalib | Organizes reusable detection code under a named package, with application code, tests and documentation in separate folders. It provides several scoring methods and tools for experiments and inference. | Use a named engine package and keep the application, tests and docs easy to find. [Anomalib repository](https://github.com/open-edge-platform/anomalib) |

### Our workflow

1. Convert UCSD Ped2 frame sequences into clips and freeze the normal training and validation split, the official test clips, and their annotations.
2. Train both neural models on normal clips. Calibrate operating thresholds on held-out normal clips and compare the models with frame differencing on the same labeled test clips.
3. Compare frame scores with frame ROC AUC and F1. Compare candidate events with event recall and false alerts. The dashboard reads saved benchmark reports and marks older frame-only reports.
4. Review candidate intervals in the dashboard. The dashboard calls FastAPI over HTTP for uploads, status, model selection, playback, evidence and reviews. FastAPI manages the saved SQLite results.

Published frame scores can use different frame sampling, split, normalization and scoring protocols. Compare candidate methods by running them against the same local protocol. In the verified UCSD sample, frame differencing matched 7 of 12 labeled events with 7 false alerts. The spatial model matched 7 with 10 false alerts, and ConvLSTM matched 5 with 11 false alerts. The sample uses one benchmark scene, so cross-camera performance remains unverified. The next model experiment should compare improvements on a second scene and retain the simple motion reference.
