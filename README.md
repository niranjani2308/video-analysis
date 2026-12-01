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

## Repository layout

Run commands from the repository root.

```text
frontend/        Streamlit dashboard and review interface
backend/api/     FastAPI routes, request schemas and SQLite models
backend/src/     Dataset preparation, training, evaluation and inference
configs/         Dataset, model, training and frozen benchmark settings
data/            Local videos, annotations and generated evidence
experiments/     Local checkpoints, logs and benchmark results
tests/           Automated tests for the API and video pipeline
docs/            Architecture and testing notes
```

The dashboard imports the backend predictor and database models directly.
Keep both folders in each branch so the dashboard can run. Use the
`frontend` branch for dashboard work and `backend` for API and ML work.

## Quick Start
```cmd
# Run test suite
python -m pytest -q

# Train baseline autoencoder
python -m backend.src.training.train --config configs/training.yaml

# Evaluate on test set
python -m backend.src.evaluation.evaluator --config configs/model.yaml

# Start FastAPI server
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000

# Launch Streamlit dashboard
python -m streamlit run frontend/app.py
```

## UCSD Ped2 benchmark

The default evaluation checks the clips and labels pinned in
`configs/ucsd_ped2_split.json` and requires both saved neural checkpoints.
The JSON report records the input and checkpoint hashes and preprocessing
settings. Event recall counts labeled intervals matched by an overlapping
candidate, with each event matched at most once. False events per hour
counts unmatched candidates per hour of evaluated footage.

Use `--output PATH` to keep an earlier report and `--smoke` to explicitly run
the synthetic check.
