# Office Video Review

## Current capabilities

The spatial Autoencoder and ConvLSTM flag unfamiliar patterns. Frame Differencing flags pixel changes. These checks have no person-level localization or action recognition. The separate fall baseline was trained on UR Fall and IMVIA. It found two staged falls and produced 32 unverified alerts on about 90 seconds of office footage. It has not been enabled for ordinary uploads.

The reviewed 77.3-second CCTV clip had 387/387 scores above a UCSD-calibrated threshold. A whole-clip flag cannot isolate an incident. The React result page reports this as inconclusive. Existing thresholds, working models, and benchmark reports are preserved.

## Run locally

From the project root, install the Python requirements and build the frontend:

```powershell
npm.cmd --prefix frontend/web ci
npm.cmd --prefix frontend/web run build
python -m uvicorn backend.src.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/workspace/. Build before starting FastAPI so it can mount the frontend. The built site uses only local assets. For frontend development, run `npm.cmd --prefix frontend/web run dev` with the API running at port 8000.

FFmpeg is used to export browser-playable event clips and to prepare fallback playback for source codecs the browser cannot decode. Put it on PATH, set `VIDEO_FFMPEG_PATH` to its executable, or use the existing local copy at `data/processed/tools/ffmpeg.exe`. The app retains exports under `data/processed/event_media` and fallback copies under `data/processed/playback`. The legacy Streamlit research interface can still be run with `python -m streamlit run frontend/src/app.py`.

## Evidence and history

Each analysis stores its score timeline and event timestamps in SQLite. React's reanalysis action creates a new record referencing the original upload. The existing run and its review decisions remain accessible. The clip and original-resolution evidence frame are extracted from the stored source on first access and retained by event ID. Event boundaries follow inference sample timestamps, rather than guaranteeing exact action onset or end between samples.

## Detection work that needs validation

- Annotate continuous office recordings, including normal activities and staged positive events. Split by recording session and ideally by camera and participant. Fit parameters on the validation set and report held-out event recall, precision and false alerts per hour.
- Validate a person and pose tracker with temporal fall logic against the motion baseline. Pose-based explanations require actual pose evidence throughout the event.
- Restricted-area detection needs a validated person detector and tracker, administrator-defined polygons and observed crossings. Access authorization requires separate access records.
- Altercations and unexpected-object alerts require action or object tracking models and task-specific labels. Keep these categories unavailable until validated.
