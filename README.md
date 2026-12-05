# Intelligent Video Anomaly Detection System — Baseline v1

An offline, reproducible video analysis application that flags deviations from learned normal patterns, generates anomaly score timelines, isolates candidate event windows with supporting evidence frames, and provides human review workflows.

## Features
- **Video Ingestion & Validation**: MP4, AVI, MOV file support with format, size, duration, and decodability validation.
- **Sampling & Preprocessing**: Configurable FPS downsampling, resize (128x128), normalization, and precise millisecond timestamp tracking.
- **Reproducible Dataset Management**: Disjoint video-level train/validation/test splits (avoiding frame-level leakage).
- **Convolutional Autoencoder & Statistical Baselines**: Unsupervised normal reconstruction, MSE/MAE reconstruction error metrics, and running frame difference baselines.
- **Adaptive Thresholding & Event Clustering**: Validation-calibrated thresholds (quantile or z-score) with temporal event grouping.
- **FastAPI REST Service & SQLite Storage**: Background analysis tasks, event logging, status monitoring, and review updates (confirmed, false-alert, uncertain).
- **React Video Review**: Video upload, timeline playback, original evidence and event review. Streamlit remains available for internal research.

## Repository layout

Run commands from the repository root.

```text
frontend/web/    React and TypeScript end-user application
frontend/src/    Internal Streamlit review interface and benchmark view
backend/src/api/     FastAPI routes, request schemas and SQLite models
backend/src/engine/     Dataset preparation, training, evaluation and inference
configs/         Dataset, model, training and frozen benchmark settings
data/            Local videos, annotations and generated evidence
experiments/     Local checkpoints, logs and benchmark results
tests/           Automated tests for the API and video pipeline
docs/            Architecture and testing notes
```

The dashboard connects to FastAPI over HTTP. Run both services for video analysis. Use the
`frontend` branch for dashboard work and `backend` for API and ML work.

## Run Office Video Review

Build the React workspace before starting the local API:

```powershell
npm.cmd --prefix frontend/web ci
npm.cmd --prefix frontend/web run build
python -m uvicorn backend.src.api.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/workspace/**. See [Office Video Review](docs/office-video-review.md)
for the evidence workflow, optional FFmpeg path, and current detection coverage.

## Internal research commands
```cmd
# Run test suite
python -m pytest -q

# Train baseline autoencoder
python -m backend.src.engine.training.train --config configs/training.yaml

# Evaluate on test set
python -m backend.src.engine.evaluation.evaluator --config configs/model.yaml

# Start FastAPI server
python -m uvicorn backend.src.api.main:app --host 127.0.0.1 --port 8000

# Launch Streamlit dashboard
python -m streamlit run frontend/src/app.py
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

## Saved analysis results

FastAPI and the dashboard use the same analysis service. After a successful
run, `GET /videos/{video_id}/result` returns the saved model, checkpoint,
threshold, timeline and reviewed events together. The dashboard reads that
same result over HTTP. React starts reanalysis through
`POST /videos/{video_id}/runs`, which creates a separate history entry while
preserving the earlier result and review decisions. The legacy direct analyze API
retains its existing behavior.

See the [project comparison](docs/architecture.md#reference-projects) for the research and layout decisions.

## Environment files

Both services start with local defaults. The backend uses the SQLite file
`video_anomaly.db` in the project root, and the frontend connects to
`http://127.0.0.1:8000`. SQLite needs no username or password.

- Copy `frontend/.env.example` to `frontend/.env` to change the API address.
  Streamlit reads it when the dashboard starts. Set `VIDEO_MEDIA_URL` if the
  browser reaches video and evidence through a different address.
- Copy `backend/.env.example` to `backend/.env` to change the SQLite file.
  From the repository root, start the backend with
  `python -m uvicorn backend.src.api.main:app --host 127.0.0.1 --port 8000 --env-file backend/.env`.
- Keep real `.env` files local. The templates belong in Git.

The React app checks analysis progress automatically. Internal Streamlit views
retain their own status controls.

## Restart recovery and manual verification

Run one FastAPI process per local SQLite database. On startup it marks
unfinished jobs as interrupted. Open **Timeline & Evidence Review**, select
the interrupted video, and click **Retry analysis**. The last successful
result and its reviews remain visible until a new run succeeds.

To check the application manually, start FastAPI and Streamlit in separate
terminals using the Quick Start commands above. Open the Streamlit URL,
upload an MP4 or select an available UCSD Ped2 clip, then open
**Timeline & Evidence Review** and click **Refresh results**. When the run
completes, review a candidate event and save a note. Refresh again to
confirm the note was saved.

## UCSD two-scene training experiment

This experiment trains the spatial autoencoder on normal footage from
Ped1 and Ped2. It keeps the official test clips out of both training and
threshold calibration. The data comes from the
[UCSD Anomaly Detection Dataset](https://www.svcl.ucsd.edu/projects/anomaly/).
Place the extracted Ped1 folder alongside Ped2 under
`data/raw/extracted_ucsd/UCSD_Anomaly_Dataset.v1p2/` before preparing the split.

```powershell
python -m backend.src.engine.datasets.ucsd_two_scene
python -m backend.src.engine.training.train --config configs/training_ucsd_two_scene.yaml
python -m backend.src.engine.evaluation.ucsd_two_scene
```

The new checkpoint is written to `experiments/checkpoints/ucsd_two_scene/`.
The comparison report in `experiments/results/ucsd_two_scene_evaluation.json`
records frame and event results for each camera scene. The existing Ped2
checkpoints and benchmark remain available.

Select **Spatial autoencoder (Ped1 + Ped2 experiment)** in the dashboard to try the new checkpoint.

## CUHK Avenue sample from Kaggle

The [Kaggle mirror](https://www.kaggle.com/datasets/hihnguynth/cuhk-avenue-dataset)
provides a third scene. The local subset is under `data/raw/kaggle/cuhk_avenue/`
with `training_videos/`, `testing_videos/`, and `testing_label_mask/`.
The importer checks that each labeled clip has one mask per frame and
converts the masks to timestamp intervals. The original dataset is described
on the [authors' page](https://jiaya.me/file/archive/projects/detectabnormal/dataset.html).

```powershell
python -m backend.src.engine.datasets.cuhk_avenue
python -m backend.src.engine.training.train --config configs/training_cuhk_avenue_kaggle.yaml
python -m backend.src.engine.evaluation.cuhk_avenue
```

The one-epoch model is a pipeline check on a small subset. Its checkpoint
and results are stored separately from the UCSD runs.

## Camera-specific UCSD thresholds

To compare the pooled UCSD cutoff with one cutoff per camera, run
`python -m backend.src.engine.evaluation.ucsd_two_scene --camera-thresholds`.
This takes the 95th percentile of normal validation scores for each
camera and writes `experiments/results/ucsd_camera_calibration.json`.

## Motion alerts with consecutive-frame confirmation

Choose **Frame differencing** and the matching Ped1, Ped2 or Avenue profile
in the dashboard. Each profile uses a threshold calibrated from normal
validation clips. Two consecutive samples must cross the threshold before
their run can contribute to an alert. These profiles are experimental and
the usual spatial autoencoder remains the API default. Use the thresholds
only for the named scenes.

Run `python -m backend.src.engine.evaluation.alert_confirmation` to reproduce
the comparison saved in `reports/False_Alert_Confirmation_Experiment.json`.

## Quick demo without downloaded datasets

Install the dependencies with `python -m pip install -r requirements.txt`.
From the repository root, run `python -m scripts.demo --verify` to generate
a video and check upload, analysis, evidence and review persistence in a
temporary database. This is a workflow check using synthetic footage.

For a manual demo, run `python -m scripts.demo` to generate a clip. Start
FastAPI and Streamlit using the Quick Start commands, choose **Frame
differencing ? UCSD Ped2**, and upload the generated clip. Open **Timeline
& Evidence Review** and refresh to see the candidate event and save a note.

The GitHub Actions workflow in `.github/workflows/checks.yml` runs the
test suite and the synthetic demo check on Linux and Windows when pushed.
