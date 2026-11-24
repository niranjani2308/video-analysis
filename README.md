# Intelligent Video Anomaly Detection System — Baseline v1

An offline, reproducible video analysis application that flags deviations from learned normal patterns, generates anomaly score timelines, isolates candidate event windows with supporting evidence frames, and provides human review workflows.

## Features
- **Video Ingestion & Validation**: MP4, AVI, MOV file support with format, size, duration, and decodability validation.
- **Sampling & Preprocessing**: Configurable FPS downsampling, resize (128x128), normalization, and precise millisecond timestamp tracking.
- **Reproducible Dataset Management**: Disjoint video-level train/validation/test splits (avoiding frame-level leakage).
- **Convolutional Autoencoder & Statistical Baselines**: Unsupervised normal reconstruction, MSE/MAE reconstruction error metrics, and running frame difference baselines.
- **Adaptive Thresholding & Event Clustering**: Validation-calibrated thresholds (quantile or z-score) with temporal event grouping.
- **FastAPI REST Service & SQLite Storage**: Background analysis tasks, event logging, status monitoring, and review updates (confirmed, false-alert, uncertain).
- **Interactive Streamlit Dashboard**: Video player, anomaly score timeline, evidence frames viewer, and review interface.

## Quick Start
```cmd
# Run test suite
python -m pytest -q

# Train baseline autoencoder
python -m src.training.train --config configs/training.yaml

# Evaluate on test set
python -m src.evaluation.evaluator --config configs/model.yaml

# Start FastAPI server
python -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8000

# Launch Streamlit dashboard
python -m streamlit run deployment/dashboard/app.py
```
