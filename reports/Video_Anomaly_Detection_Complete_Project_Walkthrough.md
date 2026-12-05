# Video Anomaly Detection — Complete Project Walkthrough

## 1. Project overview and evolution

This is an offline video review application for people examining recorded footage. A user uploads a recording, starts analysis, and reviews candidate time ranges, a frame and playable segment from the original video. The practical objective is to find moments worth human review in office surveillance. The current engine measures unfamiliar appearance or changes between sampled frames. It cannot reliably name a specific activity or decide that a person lacks authorization.

| Stage | What changed | Evidence |
|---|---|---|
| Initial implementation | Normal-video reconstruction, video ingestion, synthetic fallback and test fixtures | Local Git commit f484371 and current equivalents in backend/src/engine/ |
| Dataset and ML experiments | UCSD Ped2 became the main baseline. ConvLSTM added sequence reconstruction. Ped1 and Avenue tested scene transfer. Motion added a simpler comparator. | 47b2ee1, experiments/logs/, experiments/results/, data/splits/ |
| Workplace pilots | UR Fall and IMVIA provided staged fall/non-fall training. MOT20 supported person/background crop classification. Office samples exposed false-alert risks. | workplace_fall_baseline.json, mot20_person_baseline.json, Continuous_Fall_Evaluation.json |
| Review application | FastAPI, SQLite, Streamlit review and benchmarking, then a four-module React user interface with retained history and source evidence | 450f871 and current working tree. React files and some later API files are present locally, with changes not all represented by that commit. |

Initial reasoning was to learn normal appearance without needing labels for every potential incident. The project is now a functioning local review prototype. It has two distinct outcomes: the application can successfully process a recording, while the model can still return an inconclusive or incorrect result. Activity naming for the exact reviewed CCTV sample comes from stored AI-assisted observations matched by SHA-256, independently of inference.

**Audit scope.** Counts and line references represent the current local working tree. I read checkpoints with safe weights-only loading, inspected model/config/log/report evidence and queried SQLite in read-only mode. Browser and automated test outcomes below are recorded from the earlier implementation runs. No tests that write project data, training, installation, or source modifications were performed in this audit. Unverified means the available evidence did not establish the claim.

## 2. Actual architecture and data flow

### Training architecture

~~~mermaid
flowchart LR
  A["Raw videos or original frame sequences"] --> B["Dataset preparation and video-level splits"]
  B --> C["OpenCV FrameExtractor"]
  C --> D["PyTorch frame or sequence Dataset"]
  D --> E["DataLoader batches"]
  E --> F["CNN or CNN plus ConvLSTM reconstruction"]
  F --> G["MSE and AdamW updates"]
  D --> H["Separate normal validation clips"]
  F --> H
  H --> I["Validation loss and error percentile"]
  I --> J["Checkpoint with weights, settings and threshold"]
  J --> K["Held-out evaluation and local JSON reports"]
  C --> L["Fall motion features or MOT20 crops"]
  L --> M["Separate supervised pilot classifiers"]
~~~

### Uploaded-video analysis architecture

~~~mermaid
flowchart LR
  U["React workspace in browser"] -->|multipart upload and analysis request| A["FastAPI"]
  A -->|original media| F["Local upload directory"]
  A -->|queued status| D["SQLite"]
  A --> W["FastAPI background worker"]
  W --> P["OpenCV validation and sampled frames"]
  F --> P
  P --> M["Spatial, temporal or motion scoring"]
  M --> E["Temporal event grouping"]
  E -->|timeline, events and status| D
  E -->|peak frame| V["Local evidence storage"]
  U -->|poll status and fetch result| A
  U -->|request frame or clip| A
  A -->|OpenCV or FFmpeg reads source| F
  A -->|generated media retained by event ID| V
  U -->|review decision| A
~~~

React and FastAPI share an origin when served at /workspace/. In development Vite proxies /api to port 8000. Streamlit is an independent internal HTTP client. SQLite holds video rows, timelines, candidate events and review decisions. Source MP4/AVI/MOV files, exported JPEGs and MP4s, reports and checkpoints live on disk. No external LLM, vector database, network inference service or GPU is required for the observed app path. CUDA was unavailable in this audit environment.

| Storage | Role and current evidence |
|---|---|
| video_anomaly.db | Read-only snapshot: 37 video rows (30 completed, 7 uploaded), 18 saved timelines and 31 events (25 unreviewed, 6 confirmed). Some older completed rows are fixtures or lack timelines. A confirmed status alone does not establish verified office ground truth. |
| backend/src/api/db.py:19–65 | VideoRecord stores path, dimensions represented through duration/FPS, status and cutoff. AnalysisRecord holds one timeline per video row. EventRecord stores timing, scores, evidence path and review. |
| data/raw/uploads | Uploaded originals plus test artifacts. SQLite rows and media files need not have one-to-one correspondence. |
| data/processed/evidence | Inference-time sampled peak JPEGs. |
| data/processed/event_media and playback | Original-size evidence images, on-demand event clips, and browser-compatible video copies. Media paths are derived from saved IDs. Binary media are not database blobs. |
| experiments/checkpoints, logs and results | Trained weights, run logs, calibration and benchmark JSON. Models load from local disk. |

## 3. Technologies and where they are used

Versions below are installed versions from Python distribution metadata, Node/npm dependency inspection, SQLite and FFmpeg output. Requirements and lockfiles describe desired environments and may differ. Selection reasons describe each tool's role in the actual architecture. An original team decision record was not available for every dependency.

| Technology and version | Role and input → output | Current source evidence |
|---|---|---|
| Python 3.14.2 | Backend and numerical pipeline. Files/requests → sampled arrays, scores, persisted results | backend/src/api/main.py:161, backend/src/engine/training/train.py:54 |
| FastAPI 0.165.0; Uvicorn 0.54.0; python-multipart 0.0.34 | HTTP service, server runner, multipart parsing. Web request/video bytes → typed response/job | backend/src/api/main.py:52,161,208 |
| Pydantic via FastAPI | Validates structured request and response fields. JSON → validated objects/JSON | backend/src/api/schemas.py:17,35,67,78. Independent installed version is listed in the inventory addendum. |
| SQLAlchemy 2.1.9; SQLite 3.50.4 | ORM maps objects to local tables without a separate database service. Rows/transactions → persisted runs | backend/src/api/db.py:19,37,46; backend/src/api/analysis.py:62 |
| OpenCV 5.1.0.95 | Decode, convert colors, resize, create fixtures, extract frames. Video → BGR images/JPEGs | frame_extractor.py:44–91; event_media.py:47–85; datasets/synthetic_generator.py:13 |
| NumPy 2.4.2 | Pixel arrays, validation percentiles, temporal accumulation and motion features. Numeric arrays → statistics | train.py:214, temporal_scorer.py:49–72, train_ur_fall_pilot.py:30 |
| PyTorch 2.15.0 | Tensor batching, CNN/ConvLSTM, loss, autograd, optimization and checkpointing. Frame tensors → reconstructions or fall scores | autoencoder.py:13, conv_lstm.py:75, train.py:144–182, train_workplace_fall.py:22 |
| scikit-learn 1.9.1 | ROC/PR metrics and MOT20 LinearSVC. Scores/patch features plus labels → metrics or margin | evaluation/metrics.py:11; train_mot20_person_baseline.py:36,103 |
| SciPy 1.18.1 | Read authored MATLAB Avenue mask files. MAT data → activity intervals or mask arrays | datasets/cuhk_avenue.py:18 |
| PyYAML 6.0.4 | Parse dataset, training and model settings. YAML → Python dictionaries | training/train.py:54–140 |
| FFmpeg 7.1 essentials local build | Convert older IMVIA videos, seek and encode event ranges and playback fallback. Source video and interval → H.264 MP4 | backend/src/api/event_media.py:13,23,47; train_workplace_fall.py:79–86 |
| Requests 2.34.2 and tqdm 4.70.1 | Existing UCSD acquisition utility. Archive URL and stream → local archive and progress | datasets/ucsd_benchmark.py:40. Not called by ordinary UI uploads. |
| React/React DOM 19.3.1; TypeScript 5.9.3 | Browser views and typed metadata, state and review controls. API JSON/inputs → DOM | frontend/web/src/main.tsx:19,31,53,100,208,271 |
| Node 24.21.0; Vite 7.3.8 | Frontend build, local dev server and HTTP proxy. TypeScript/CSS → static assets | frontend/web/vite.config.ts, package.json and package-lock.json |
| Tailwind CSS and Vite plugin 4.3.5 | Utility classes and local generated CSS. Class names → responsive styles | frontend/web/src/styles.css and main.tsx |
| Local shadcn-style Button, CVA 0.7.1, clsx 2.1.1, tailwind-merge 3.7.3, Lucide 0.468.0 | Component styling, class resolution and icons. Variant/props → styled button or SVG | frontend/web/src/button.tsx and main.tsx. No separately installed shadcn runtime or broad registry component set was found. |
| Streamlit 1.67.0, Plotly 7.1.0, pandas 3.0.1, HTTPX 0.28.1, python-dotenv 1.2.4 | Internal workbench retained. Reads API, environment settings and report JSON for tables and plots | frontend/src/app.py, benchmark.py, api_client.py:9 |
| pytest 9.2.0, FastAPI TestClient, browser Playwright | Fixtures and assertions. Videos/API calls and DOM actions → test results | tests/conftest.py, tests/test_api.py, tests/test_event_media.py. Browser checks were executed using workspace-accessible Playwright, without a checked-in React browser suite. |
| torchvision 0.29.2, matplotlib 3.10.8, Pillow 12.1.1 | Installed and declared. Direct use was not established in the active reviewed inference or React paths. | requirements.txt; no matching active direct imports in backend/src and frontend/src in this audit. |

The legacy tracked path layout includes backend/api and frontend/app.py. The working app uses backend/src/api, backend/src/engine and frontend/web. Pose estimation, semantic event classification, dependable full-frame object tracking and office policy rules remain proposed.

## 4. Dataset inventory and training provenance

**Counts:** 193 raw video files under data/raw, **142 exact-byte-unique** by SHA-256. The earlier six external user samples add six distinct videos (**148 combined**). There are also 20 generated MP4s under data/processed; these are derivatives, not new source recordings. The raw inventory includes 47 uploads, duplicates, demos and test artifacts. The previous dataset workbook's 147 unique figure reflects its earlier scope and snapshot. Six public benchmark datasets are available if Ped1 and Ped2 are counted separately. Raw UCSD source frames represent **98 sequences** (Ped1 34 train + 36 test, Ped2 16 + 12), also represented in MP4. The extracted UCSD folder has 18,560 TIFF frames and 4,010 BMP mask files. Twenty-two mask directories are annotations, not additional videos.

| Dataset Name | Source | Environment | Activities | Labels | Normal Count | Abnormal Count | Total Count | Training/Validation/Testing Usage | Associated Model | Reason for Selection | Current Status |
|---|---|---|---|---|---:|---:|---:|---|---|---|---|
| UCSD Ped1 | UCSD Anomaly Detection archive | Outdoor pedestrian walkway | Pedestrians; sampled vehicles. Events lack verified local subtype | Normal pool and generic anomaly time windows | 34 | 36 with anomaly intervals | 70 | 27/7 normal for combined experiment; 36 official test | Two-scene spatial AE; motion evaluation | Test another camera/scene | Downloaded, converted, trained and evaluated |
| UCSD Ped2 | UCSD archive | Outdoor pedestrian walkway | Walking; biking, skating, carts and vehicles | Normal pool; timed local event labels including biker_cart and skater_vehicle | 16 | 12 with anomaly intervals | 28 | Original spatial 12/3, 1 normal holdout in frozen manifest, 12 official test; ConvLSTM logs 12/3; two-scene 12/3 plus official test | Spatial AE, ConvLSTM, two-scene AE, motion | Reproducible normal-only benchmark | Trained and evaluated |
| CUHK Avenue subset | Kaggle mirror hihnguynth/cuhk-avenue-dataset | Outdoor campus | Walking and standing observed; anomaly subtype unverified | Normal pool; test masks converted into time windows | 4 | 4 with anomaly intervals | 8 | 3/1/4, same subset across two runs | Avenue spatial AE, cross-scene comparisons | Transfer beyond UCSD | Subset complete; full archive download incomplete |
| UR Fall | University of Rzeszów UR Fall | Staged indoor RGB/depth composites, cam0 | Daily activities and staged falls | daily_activity and staged_fall as clip labels | 7 | 7 | 14 | Initial 4 train, 2 test; revised 8/2/4 | Linear fall models and workplace pilot | Add explicit fall positives/negatives | Videos used; partial RGB archives unused |
| IMVIA | DOI 10.25666/DATAUBFC-2024-04-09 | Coffee rooms and home | Staged falls, non-fall activity and derived pre-fall excerpts | Fall start/end frames; one labeled non-fall video | 1 | 8 | 9 unique, 10 local AVIs | Coffee 01 train, Coffee 02 validation, Home 01 test | Workplace fall classifier | Indoor scenes beyond UR Fall | Nine used, one exact duplicate excluded |
| MOT20-01 | MOTChallenge | Crowded indoor concourse | Pedestrians | Person boxes and anonymous tracks; sampled backgrounds | N/A | N/A | 1 video | 844/100/162 train/validation/test patches with disjoint frame blocks and positive track IDs | HOG + LinearSVC | Person/background research | Trained and evaluated as crop classifier |
| User sample1 | User-provided office clips and CCTV montage | Wide office views and multi-camera montage | Walking, seated work, standing, uncertain lowering | AI-assisted and pending human review | Not Verified | Not Verified | 3 | One 480p historical weak training negative; two office exploratory continuous tests; montage excluded from single-camera fall tests | Earlier office-negative pilot; current evaluation only | See normal appearance in a workplace | Not verified as labeled workplace ground truth |
| Earlier user sample | User-provided external media | Mixed indoor and outdoor, some handheld | Crowds, pedestrian movement, vehicles | Sampled observations only | Not Verified | Not Verified | 6 | Exploratory review only | Observe camera and scene shifts | Outside repository; no verified training |
| Synthetic fallback | Project generator | Colored shape on dark background | Programmed normal movement | Normal by construction | 6 paths, 1 unique | 0 | 1 exact unique | Fallback code exists. Current reported checkpoint training uses UCSD/Avenue, not this fallback. | Fallback training path | Exercise data flow without public data | Available, training use unverified |
| Synthetic benchmark | Project generator | Colored shapes on dark background | Smooth orbit, erratic motion, box entry; one demo | Two known abnormal intervals, one normal scenario, demo separately | 1 | 2 | 4 paths | App testing and evaluator smoke path | Multiple detector checks | Known timing for aggregation, evidence and regression tests | Not evidence of office accuracy |
| Demo, sample, uploads | Local files and app uploads | Mixed or unverified | Some duplicate source videos; others unverified | No consistent ground truth | Not Verified | Not Verified | 1 subtitled demo, 1 standalone sample, 47 upload paths | Demo and application checks; no additional verified training | App workflow | Play and review uploads | Exact duplicates and test fixtures exist |

Counts refer to source video labels or normal training pools, so a test video containing an anomaly can also have many normal frames. IMVIA pre-fall windows are extra examples, not extra videos. Audit sources include data/splits/*.json, configs/ucsd_ped2_split.json, data/annotations/ucsd_ped2_annotations.json, data/raw/workplace_public/*/manifest.json, ur_fall/v2_split.json, workplace_samples/video_sample1/weak_labels.json, logs and checkpoint metadata. UR + IMVIA workplace split is **12/5/6 videos and 16/7/8 model samples**. The six older synthetic fallback paths share content. They must be deduplicated before any future split. The manually reviewed label workbook is useful for inspection, but an AI-assisted observation does not replace confirmed labels.

The public datasets provide benchmark coverage. They lack representative office camera conditions, long verified normal recordings, and ground truth for restricted zones, access decisions, altercations or unattended assets. Collect authorized workplace clips with reviewable time ranges for routine walking, sitting, standing, bending, kneeling and occlusion, plus safely staged positives. Split by camera/session and participant where possible. Lock evaluation clips before calibration.

## 5. Execution-order source code walkthrough

Line numbers refer to the current working tree. Paths in this section are relative to the repository root.

| Order | Actual code and key lines | Input → processing → output |
|---|---|---|
| 1. Prepare UCSD | backend/src/engine/datasets/ucsd_benchmark.py:40,71,91,134; ucsd_two_scene.py:18 | Download/extract utility and ordered image sequences → MP4 and labeled time ranges. Existing inputs are reused. |
| 2. Prepare Avenue | backend/src/engine/datasets/cuhk_avenue.py:18 | Normal AVI clips and test MAT masks → manifest, labels and verified file hashes. |
| 3. Choose source and split | backend/src/engine/training/train.py:20–52,99–125; datasets/dataset_split.py:14,23 | Prefer UCSD normal files, or a configured hashed manifest. Fallback generator if needed. Split whole recordings before sampling. |
| 4. Decode and preprocess | backend/src/engine/ingestion/video_loader.py:55–141; preprocessing/frame_extractor.py:44–91 | OpenCV validates dimensions, duration, FPS and readability. Decode selected BGR images, convert RGB, resize and normalize. |
| 5. Batch frames | backend/src/engine/datasets/dataset_loader.py:13–73; training/train.py:129–136 | Frame records → PyTorch DataLoader batches. Shuffled training, ordered validation. |
| 6. Batch sequences | backend/src/engine/datasets/sequence_dataset.py:13–77; training/train_conv_lstm.py:43–68 | Per-video frames → overlapping within-video windows, eight frames per sequence and training stride four. |
| 7. Build and fit | backend/src/engine/training/train.py:144–182; train_conv_lstm.py:60–87 | Model layers and initial weights → reconstructed input → scalar loss → gradients → AdamW weight update. |
| 8. Validate and save | backend/src/engine/training/train.py:194–257; train_conv_lstm.py:98–137 | Normal held-out batches → validation loss and errors → percentile cutoff, best checkpoint plus spatial final checkpoint. |
| 9. Upload and run | frontend/web/src/main.tsx:19,53–96; backend/src/api/main.py:161–244 | File picker and object URL preview → multipart upload → validated local media and video row → queued background job. |
| 10. Load and score | backend/src/api/analysis.py:62–87; backend/src/engine/inference/predictor.py:53–145 | Checkpoint or motion profile plus file → sampled timeline. Spatial mean reconstruction error, temporal averaged error or motion difference. |
| 11. Group and store | backend/src/engine/inference/event_detector.py:49–142; backend/src/api/analysis.py:89 onward | Score flags → candidate intervals, peak evidence and timing → transaction commits timeline, events and completed status. |
| 12. Display and review | frontend/web/src/main.tsx:100–205; backend/src/api/main.py:294,318,346 | Poll status, fetch saved result, click timeline → seek player. Review PATCH persists selected status. |
| 13. Extract media | backend/src/api/event_media.py:23,47–85; backend/src/api/main.py:128,142 | Original recording plus stored peak frame or interval → cached full-size JPEG, H.264 segment or compatibility playback. |
| 14. Reanalysis | frontend/web/src/main.tsx:21,151; backend/src/api/main.py:247–258 | Existing recording → new run record sharing original media → fresh saved result, keeping older reviews. |

Actual training entry points are available under backend.src.engine.training.train, train_conv_lstm and train_workplace_fall. The UI does not train models. Runtime uses python -m uvicorn backend.src.api.main:app and frontend/web/src/main.tsx. The built React application is served at /workspace/ when dist/index.html exists at API startup.

### Read the training loop

From backend/src/engine/training/train.py:178–182:

~~~python
optimizer.zero_grad()
recon = model(batch_tensors)
loss = model.compute_loss(batch_tensors, recon)
loss.backward()
optimizer.step()
~~~

Line 178 clears gradients from the previous batch. Line 179 reconstructs each input with the current weights. Line 180 calculates one scalar error for this batch. Line 181 traces the computations backward to find each parameter's effect on loss. Line 182 updates those parameters. Validation uses the same forward path without updates. The checkpoint is selected by validation loss, not by accuracy on official test clips.

### Read the numerical conversion

In backend/src/engine/preprocessing/frame_extractor.py:73–84, the color conversion, resize and tensor conversion are:

~~~python
frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
resized_rgb = cv2.resize(
    frame_rgb,
    (self.frame_size[1], self.frame_size[0]),
    interpolation=cv2.INTER_AREA
)
tensor = torch.from_numpy(resized_rgb).permute(2, 0, 1).float()
if self.normalize:
    tensor = tensor / 255.0
~~~

Line 73 puts red first. The resize uses width, height for OpenCV. Line 82 places channels before spatial axes and converts to float. Line 84 scales the values to match the sigmoid decoder. video_preprocessor.py:48 stacks the sampled tensors for inference.

## 6. Preprocessing, with shapes and numerical examples

OpenCV decompresses video with VideoCapture and reads BGR images in order. FrameExtractor:55–91 reads reported FPS and advances a floating sampling index by max(1, source FPS / target FPS). For 25 FPS sampled at 5 FPS, original indices 0, 5, 10 represent 0.0, 0.2, 0.4 seconds. The CCTV clip yielded 387 selected samples over 77.28 seconds. A non-integer ratio rounds the selected index up at each target. Time is derived from original index / reported FPS, with millisecond rounding. It may differ from exact presentation timestamps for variable-frame-rate video.

| Step | Shape | Example or reason |
|---|---|---|
| Decoded frame | [H,W,3] uint8 BGR | [30,80,200] uses blue, green, red order. |
| Color conversion | [H,W,3] uint8 RGB | [200,80,30] puts red first. |
| INTER_AREA resize | [128,128,3] uint8 | Predictable model shape and lower compute. Small objects can disappear and aspect ratio can be distorted. |
| Permute, float, scale | [3,128,128] float32 | 200 / 255 = 0.7843. 49,152 channel values per frame. |
| Stack and batch | [N,3,128,128] or [B,3,128,128] | N sampled frames or B batch examples. |
| Sequence | [B,8,3,128,128] | First-to-last span is 1.4 seconds at 5 FPS. |

Training and inference share FrameExtractor and use 5 FPS, 128 × 128 and [0,1] for the inspected autoencoder checkpoints. The YAML ImageNet mean/std values are not applied by this path. Training reads YAML; runtime predictor defaults currently agree. Changes to checkpoint preprocessing would need explicit runtime enforcement. ConvLSTM training stride is four, inference stride is one for overlapping averages. Fall uses 10 FPS and grayscale motion features, cropping the RGB half in revised UR runs. MOT20 uses grayscale 64×128 crops.

## 7. Complete model architecture and parameters

### Spatial ConvAutoencoder

Purpose: reconstruct normal appearance from a compact representation. Trained, evaluated and integrated. Ped2, two-scene and Avenue weights use the same layers. The API at backend/src/api/main.py:70 registers the first two spatial variants. Avenue neural checkpoints are local evaluation artifacts.

| Layer | Exact settings | Output per frame |
|---|---|---|
| Input | Normalized RGB | 3×128×128 |
| Encoder 1–4 | Conv2d kernel 4×4, stride 2, padding 1, channels 3→32→64→128→256. BatchNorm and LeakyReLU 0.2 after each. | 32×64×64 → 64×32×32 → 128×16×16 → 256×8×8 |
| Bottleneck | Flatten 16,384 values, Linear 16,384→128 then 128→16,384 | 128 latent values → reshape 256×8×8 |
| Decoder 1–4 | ConvTranspose2d kernel 4×4, stride 2, padding 1, channels 256→128→64→32→3. First three use BatchNorm and LeakyReLU; last uses sigmoid. | 128×16×16 → 64×32×32 → 32×64×64 → 3×128×128 |

**5,592,259 trainable parameters** verified from checkpoint weights/biases, excluding running buffers. Four encoder convolutions, four decoder transposed convolutions, two linear layers and seven BatchNorm layers. Code: backend/src/engine/models/autoencoder.py:13–112; save at 115, load at 147. Its reconstruction is sensitive to differences in scenes, lighting and overlays and does not identify individual actions.

### ConvLSTM Autoencoder

Purpose: learn appearance with context across nearby frames. Trained on Ped2, evaluated and integrated as temporal. Source: backend/src/engine/models/conv_lstm.py:16–190.

| Layer | Exact settings | Tensor shape |
|---|---|---|
| Input | B batches and T=8 selected frames | [B,T,3,128,128] |
| Spatial encoder | Flatten B and T. Two Conv2d layers kernel 4, stride 2, padding 1, channels 3→32→64 with BatchNorm and LeakyReLU 0.2. | [B×T,32,64,64] then [B×T,64,32,32] |
| Temporal core | Two ConvLSTM cells. Each combines 64 input and 64 hidden channels. Kernel 3, stride 1, padding 1, 256 outputs split into four 64-channel gates. Sigmoid input, forget and output, tanh for candidate and output shaping. | Each hidden/cell state [B,64,32,32]. Collected sequence [B,T,64,32,32]. |
| Decoder | Transposed convs kernel 4, stride 2, padding 1, 64→32→3. BatchNorm and LeakyReLU then sigmoid. | [B×T,32,64,64] then [B,T,3,128,128] |

**659,331 trainable parameters** verified. Each recurrent layer shares weights across time and starts with zero hidden and cell state in each new window. It does not carry memory across uploads. Short inputs repeat the last frame to reach eight and score the real samples. Its bottleneck is a spatiotemporal feature map.

### Observed training and checkpoints

All reported autoencoders use MSE, AdamW at 0.001 and weight decay 0.00001, seed 42. Batch size 16 for spatial and 8 for temporal. Actual epochs and loss come from logs, JSON and inspected checkpoint metadata.

| Checkpoints under experiments/checkpoints | Training evidence | Epochs | Best val loss | Cutoff |
|---|---|---:|---:|---:|
| best_autoencoder.pt, last_autoencoder.pt | Ped2 945 train and 240 val frames | 15 | 0.00142380 | 0.00270902 |
| best_conv_lstm.pt | Ped2 217 train and 56 val sequences | 10 | 0.00071204 | 0.00106300 |
| ucsd_two_scene/best_autoencoder.pt and last | Ped1+Ped2 3,645 train and 940 val frames | 4 | 0.00215748 | 0.00610334 |
| cuhk_avenue_kaggle/best_autoencoder.pt and last | Avenue 587 train and 29 val frames | 1 | 0.01390779 | 0.01500448 |
| cuhk_avenue_trained/best_autoencoder.pt and last | Same Avenue split | 3 | 0.00973179 | 0.01089730 |

Spatial checkpoint payload includes model settings, state dict, epoch, validation loss, calibrated cutoff, metadata and optimizer state when passed. Verified ConvLSTM benchmark recalibrates with overlapping inference windows and uses a slightly different cutoff near 0.001066. App defaults use the stored checkpoint value. The scene-calibrated two-scene research experiment does not make runtime scene-aware.

### Frame Differencing, fall and person crop pilots

- **Frame Differencing.** models/statistical_baseline.py:11–56 computes mean absolute RGB change between consecutive samples. First score is zero. No neural layers, optimizer, weights or checkpoint. Three registered profiles use normal-validation cutoffs: Ped1 0.01821332, Ped2 0.00960808, Avenue 0.01769033. Two high frames are required by inference/alert_confirmation.py:7 and configs/motion_alerts.json. Detects image change, including motion from people, background or camera.
- **Fall classifiers.** train_ur_fall_pilot.py:30–43 computes seven grayscale NumPy motion features: motion mean/p90/max, vertical motion-centroid shift mean/p90, and lower-image motion share mean/p90. Standardization uses training means and scales. A PyTorch Linear(7,1) has 8 trainable parameters, no hidden layers or kernels. Sigmoid at inference, BCEWithLogitsLoss in training, AdamW at 0.03 with weight decay 0.1, 100 full-batch updates. Checkpoints ur_fall_pilot.pt, ur_fall_office_pilot.pt, ur_fall_v2.pt, ur_fall_collected_baseline.pt and workplace_fall_baseline.pt have a stored 0.5 cutoff. The expanded UR-only comparator used 0.4. Early UR pilots used broader clip labels, the office pilot included the weak negative at weight 0.5, and the combined pilot adds IMVIA timed examples. evaluate_continuous_fall.py:25 scores ten-frame windows at stride two and groups at least two positive windows. Trained and evaluated experimentally, not integrated into the ordinary API. No anatomical posture measurements are produced.
- **MOT20 HOG + LinearSVC.** train_mot20_person_baseline.py:18–29 computes Sobel gradients and nine orientation bins in 8×8 cells, then normalizes 2×2 cell blocks. A 64×128 patch provides 7×15 blocks × 36 values = 3,780 features. LinearSVC C=0.01, random_state=42. The NPZ contains 3,780 weights, one intercept and cutoff; no neural kernels, epochs or Adam. Ground-truth person boxes and sampled negative crops supply input. Implemented, trained, evaluated on crops only and not integrated into upload inference.

## 8. How the neural model learns

A neural network is a sequence of math operations with adjustable weights. A filter slides across small image patches. In a simple two-number example, a filter [1, −1] over [0.8, 0.2] gives 0.6, suggesting a strong edge. A bias adds an offset. Real filters have many channels and learn useful patterns. The project uses stock PyTorch layer initialization; it does not fill filters by hand. A standard Linear layer with fan-in n starts within roughly ±1/sqrt(n), and convolution initialization similarly depends on fan-in. BatchNorm starts with scale 1 and offset 0. A seed controls randomness.

Forward propagation compresses and reconstructs images. For target [0.2, 0.8] and reconstruction [0.4, 0.7], squared errors are [0.04, 0.01], so MSE is 0.025. The real spatial score averages all 49,152 channel values. ConvLSTM scores each frame and inference averages overlapping estimates. An error of 0.004 exceeds the base cutoff near 0.00271, but it does not describe a specific action or probability.

For a single squared error the derivative with respect to prediction is 2(prediction − target). At 0.4 versus target 0.2 it is +0.4, so a small step lowering prediction reduces that local loss. Autograd applies the chain rule through each layer. AdamW keeps moving averages of gradients and squared gradients, corrects their initial bias and adjusts learning steps. It applies weight decay separately. A batch is one update over several examples; an epoch is one pass through training batches. Validation runs without updates. The saved state dict restores weights and BatchNorm state; model.eval changes training-specific behavior and no_grad avoids building the training graph.

## 9. How uploaded-video inference works

1. React upload creates a browser preview and POSTs multipart. FastAPI validates extension, size (200 MB default), duration (600 seconds default), metadata and decode, then stores a row and original file.
2. Analyze selects an available registered neural model, ordinarily Ped2 spatial. Advanced Testing supports manual profile and cutoff. The current ordinary path checks availability, not the office context. SQL prevents duplicate in-flight requests on the same row, then FastAPI starts the worker.
3. Predictor loads weights and a cutoff. Spatial MSE, temporal window-averaged error, or adjacent frame motion produce samples. Scores at or above the cutoff are flagged. A validation percentile defines the baseline cutoff, not a probability of an activity.
4. EventDetector groups flagged runs, merges nearby clusters and selects the maximum-score sample as peak evidence. Runtime defaults are 0.4 s minimum and 0.8 s merge gap. The duration check only rejects single-sample clusters. Start/end are the first and last sampled timestamps, not independently inferred true onsets. The YAML lists other grouping defaults, but the predictor constructs EventDetector() without passing them.
5. The worker commits the timeline, events and completed status together. Failure and restart recovery write failed/interrupted statuses. React polls about every 1.5 seconds while pending. Reanalysis creates a new video row through /runs while sharing the source path. Legacy /analyze can replace events for the row it runs against.
6. The Results UI returns Inconclusive for an empty timeline or at least 95% of raw scores over threshold. A usable zero-event run shows the requested no-activity message. A nonsemantic candidate is an unidentified pattern. The 95% check does not fix the model or rewrite ground truth.
7. Evidence uses original peak frame index via OpenCV and original start/end via FFmpeg. A full-resolution frame or silent H.264 clip is retained on first access, with a temporary file replaced atomically. Browser codec errors can trigger full playback transcode. No bounding box or specific action is inferred from a global score. Restricted area crossings and authorization are not detected.

## 10. Application modules

| Module | Frontend | APIs and storage | Status |
|---|---|---|---|
| Video Analysis | Upload and Results, frontend/web/src/main.tsx:53,100. Preview, automatic state, timeline, seek, reasons and event review. | POST /videos and /analyze; GET /status, /result, /media, /playback; GET event media and PATCH review. | Core workflow verified. Semantic recognition pending. |
| Analysis History | Filename search, status filter, reopen and rerun. History :208. | GET /videos and POST /videos/{id}/runs. Individual rows keep previous results and decisions. | Verified within current scope. No explicit parent lineage or richer filters. |
| Model Evaluation | Research and EvaluationMetrics :247,271. Saved reports and benchmark sample runner. | Evaluation report/sample routes at API main.py:261–286. Sample runs enter normal history. | Metric display verified. Sample inference is different from running a full benchmark suite. |
| Advanced Testing | ScorePlot and Research :225,271. Synthetic clips, manual model, threshold override and raw inference. | /models, /evaluation/samples and AnalysisRequest.threshold; standard result API. | Preserved as a separate module. Not every threshold/model combination tested. |

Review labels confirmed, false_alert, uncertain and unreviewed are workflow states. Saving them does not automatically recalibrate the model or produce training truth.

## 11. Model evaluation and held-out results

ROC-AUC measures the ranking of positive over negative examples across thresholds. PR-AUC summarizes the precision–recall curve. Precision is the fraction of predictions that are correct; recall is the fraction of positives found. F1 is their harmonic mean. False positives flag normal data and false negatives miss annotated data. Frame-level values and event-level values are different. The evaluator pairs overlapping predicted and annotated intervals at most once (backend/src/engine/evaluation/metrics.py:79). Extra matches after the first can count as false events. A frame false-alarm rate is not the number of incident notifications per hour.

### Frozen UCSD Ped2 benchmark

experiments/results/ucsd_event_evaluation_verified.json records **12 videos, 1,005 samples, 825 positive frames and 12 labeled events**. Frame FN below is derived from reported recall and support. Latencies are recorded inference measurements, not total user waiting time.

| Method | ROC-AUC | PR-AUC | Frame precision | Recall | F1 | Frame FP / FN | Events matched / missed | False events | ms/sample |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Spatial AE | 0.6678 | 0.8989 | 0.8781 | 0.3406 | 0.4908 | 39 / 544 | 7 / 5 | 10 | 22.244 |
| ConvLSTM | 0.6027 | 0.8703 | 0.9282 | 0.2036 | 0.3340 | 13 / 657 | 5 / 7 | 11 | 514.682 |
| Frame Differencing | 0.6793 | 0.8999 | 0.9375 | 0.3636 | 0.5240 | 20 / 525 | 7 / 5 | 7 | 0.205 |

evaluation_report.json and ucsd_event_evaluation.json record different latency values. The former also uses a slightly different temporal cutoff. Older illustrative figures in docs/BASELINE.md should not be presented as frozen Ped2 results.

| Experiment | Recorded result and interpretation |
|---|---|
| Combined Ped1+Ped2 model | Global threshold matched 6 Ped1 events with 3 false, and zero Ped2 events. Scene-calibrated Ped2 matched 7 with 11 false. Evidence: ucsd_two_scene_evaluation.json, ucsd_camera_calibration.json. |
| Ped2 grouping | Original 11 false included 8 duplicate overlaps. A 1.4 s merge experiment reduced duplication to 2 and false events to 3, preserving 7 matches. This is not deployed proof of zero duplicates. Source: reports/UCSD_Event_Grouping_Experiment.json. |
| CUHK Avenue | Three-epoch model ROC-AUC 0.6267, PR-AUC 0.7636, precision 0.6857, recall 0.6154, F1 0.6486. Three matched and zero false events on four subset videos, with 22 false-positive frames. One-epoch F1 0.6395. Source: cuhk_avenue_trained_evaluation.json. |
| Fall | UR-only and expanded models reported precision/recall/F1 1.0 on eight samples from six test videos. Continuous test matched two staged falls without extra events in those two videos. The 32 alerts in about 90 seconds of office video remain unverified. |
| MOT20 | Held-out crop classifier: 162 patches, ROC-AUC 0.9971, precision 0.9302, recall 0.9877, F1 0.9581, 6 FP and 1 FN. This does not measure end-to-end person localization. |

### Why the application can flag ordinary video

The 77.28-second CCTV clip produced **387/387 scores over 0.00270902**. Its minimum **0.050989** was already about 18.8× above cutoff. Peak **0.221218** occurred on the black first frame at **0.000 s**. EventDetector chooses argmax, so that frame became the evidence. The clip grouped into one interval **0–77.2 s** because every sample was flagged (merging did not cause the saturation). Removing the black frame alone would leave the street scene above threshold. The model trained on a campus walkway and cannot reliably transfer to this rainy street.

The 480p office clip separately produced **296/296** over cutoff in a recorded default-model test. Normal walking or sitting is not inherently an anomaly but can look unlike the training scene. The smooth-circle synthetic was normal by construction. Spatial AE flagged 20/20 samples, whereas Frame Differencing yielded zero events. One box-intrusion motion test returned 0.8–1.0 seconds, while scripted truth was 1.0–2.5 seconds. Synthetic clips are useful for workflow and regression checks, not office accuracy. Low benchmark recalls show substantial missed events or frames even on campus; better event grouping cannot recover frames whose scores stay below cutoff.

### Test evidence and limits

- Earlier implementation recorded **32 passed Python tests** after fixing a default predictor call. The preceding run had **31 passed and 1 failed** because its test adapter did not accept the new cutoff argument. The media test used FFmpeg; it can skip on systems without FFmpeg. No tests that create records or files were rerun during this read-only audit.
- Tests cover ingestion, corruption, sampling, dataset splits, model checkpoint round trips, sequence padding, motion confirmation, grouping, metrics, API lifecycle, restart recovery and media.
- Executed browser checks verified upload/preview, completion, timelines, source frame, clip playback and download, reviews, independent rerun history and research navigation. Initial multi-event playback failed on a source codec; the compatibility fallback was subsequently verified. A three-event UCSD test sought to **15.6 s** and verified separate evidence pairs. A normal smooth clip under a motion profile verified the zero-event message. The production build succeeded.
- No complete checked-in React browser suite, representative office release benchmark, or validated restricted-entry/semantic-event tests were found. App functionality and model validity are separate results.

## 12. Current implementation status

| Module/Feature | What Was Implemented | Technology Used | Source File | Current Status | Testing Evidence | Remaining Work |
|---|---|---|---|---|---|---|
| Upload and preview | Browser preview and multipart validation | React/FastAPI/OpenCV | main.tsx:53, API main.py:161 | Completed and verified | Real upload and invalid MP4 | Wider codec/size coverage |
| Local processing | Queue, SQL claim, status, restart recovery and polling | FastAPI/SQLite | API analysis.py:38,62 | Completed and verified locally | Lifecycle and browser completion | Durable queue and progress stages |
| Video Analysis | Available-model choice, grouping, result text | React/PyTorch | main.tsx:100, predictor.py:108 | Partially completed | Saved CCTV and office outputs | Office calibration and semantic model |
| History | Search, status filter, preserved React reanalysis | React/SQLite | main.tsx:208, API main.py:247 | Completed and verified for current scope | Two runs retained in browser check | Explicit lineage and retention |
| Model Evaluation | Saved reports and benchmark sample execution | React/JSON/FastAPI | main.tsx:247,271; API main.py:261 | Completed and verified for current scope | Browser metric display | Full benchmark job management if needed |
| Advanced Testing | Manual models, synthetic tests, cutoff and scores | React/Pydantic | main.tsx:225,271, schemas.py:78 | Implemented but not fully validated | Navigation and real motion sample | All override combinations |
| Evidence and review | JPEG, clip, source seek, download and status | OpenCV/FFmpeg/React | event_media.py:23,47, API main.py:346 | Completed and verified on tested media | Real clips and timeline seek | VFR, wider codecs and retention |
| Grouping and duplicates | Sample confirmation and temporal clustering | Python/NumPy | event_detector.py:49, alert_confirmation.py:7 | Partially completed | Unit grouping and benchmark experiments | Independent office validation |
| Fall detection | Trained motion classifier and separate evaluator | PyTorch/OpenCV | train_workplace_fall.py, evaluate_continuous_fall.py | Partially completed | Staged positives and provisional office alerts | Improve, validate and integrate |
| Restrictions and specific activities | No full-frame semantic detection verified | Proposed person tracker and rules | None verified | Planned but not started | None | Labels, localization and rules |
| Shared deployment and security | Local web/API storage and persistence | FastAPI/SQLite | API main.py:60,373; db.py:7 | Partially completed | Local deployment | Access and retention controls, release checks |

## 13. Pending work and limitations

- **Dataset coverage and labeling:** Human review of the office labels is pending. Gather authorized continuous footage with walking, sitting, bending, kneeling, occlusion and safe staged incidents. Record camera/session and uncertain ranges. Actor independence in the small staged fall evaluations is unverified.
- **Office model and calibration:** Existing thresholds transfer poorly. Calibrate on separate normal validation footage per suitable camera, compare event recall and false alerts/hour, and retrain only if held-out evidence shows a need. Compare preprocessing tensors directly and enforce checkpoint settings.
- **Activity identification:** Global image scores cannot establish a particular person, object, pose, or physical altercation. Validate person tracking, pose or action models before returning named alerts. Integrate the fall pilot only after the continuous office results justify it. Restricted entry requires a polygon, valid track, and observed crossing. Lack of permission must be verified separately with authorization records.
- **Video and evidence:** Tested paths work, but variable-frame-rate, odd dimensions, malformed media, storage failures and cache retention need explicit coverage. Sample timestamps bound candidate segments, not exact action onset. No reliable bounding-box localization is available.
- **Frontend/API/DB:** Measured progress stages and adjudicated training labels remain pending. Separate history entries share source files, so retention must preserve shared references. SQLite create_all is not a versioned migration system. The old endpoint can still overwrite analysis for a reused ID.
- **Performance:** Decode and sample tensors are held in memory. ConvLSTM repeats window work. Profile decode, inference, database write, encoding and peak RAM independently; no new RAM measurement was made.
- **Security/deployment:** The API defaults to local operation, has permissive CORS and no verified user access policies. Protect videos/evidence, enforce upload size before copying, define retention and backup/restore, and use trusted local checkpoints because runtime uses weights_only=False. A clean-machine install, multi-user reliability and security testing remain unverified.

## 14. Prioritized development roadmap

| Priority | Work and rationale | Approach and source files | Prerequisite, result and verification |
|---|---|---|---|
| **1. Immediate: build a frozen, human-verified office evaluation** | Learn where the model works before changing thresholds or models | Review reports/Workplace_Fall_Label_Review.xlsx. Store frame/time labels and video hashes under data/annotations. Reuse backend/src/engine/evaluation/metrics.py and fall continuous matching. | Authorized office footage, verified labels and disjoint validation/test recordings. Publish event P/R/F1, missed events, false alerts/hour and duplicates by camera. Check no duplicates cross splits. |
| 2. Improve transfer and grouping | Reduce saturation, duplicate alerts and timestamp errors | Compare extractor outputs and cutoff distributions using frame_extractor.py, predictor.py, event_detector.py and configs. Fit on validation only and calibrate by camera if justified. | Frozen office test. Verify improvement at acceptable recall and matched boundaries. |
| 3. Fall specialist | Add reliably supported activity names and explanations | Compare the existing motion model with person/pose temporal evidence before adding dependencies. Add an inference adapter and evidence schema only after it passes office tests. | More staged positives and hard negatives. Verify held-out continuous fall detection and evidence that supports any claimed posture. |
| 4. Restricted zones | Use context for allowed-area checks | Validate tracking, then implement polygon crossing, debounce/occlusion handling and review UI through API, SQLite and React. | Configured camera/zone and annotated crossings. Verify crossing detection; check authorization only against explicit records. |
| 5. Harden workflow | Improve reliability and privacy | Add versioned storage, run lineage, resumable jobs where needed, evidence retention, metrics and reproducible browser tests. | Deployment requirements. Verify backup/restore, resource limits, role access, restart and codec compatibility. |
| 6. Add further semantic classes | Avoid inference claims without evidence | Evaluate separate temporal or object classifiers with actual labels and uncertainty outputs. | Independent positives and hard negatives for each supported class. Publish event-level metrics before integration. |

## 15. Final project summary

The project began with normal-frame reconstruction and controlled synthetic inputs. It now provides a React/TypeScript end-user workspace, internal Streamlit testing, FastAPI, SQLite, OpenCV, PyTorch and FFmpeg. It uploads video, runs analysis, stores candidate time ranges, and provides evidence, playback and human review. Six public benchmark datasets or subsets are present. The current local raw inventory is **193 video files and 142 exact-unique sources**, plus six distinct external sample files. Confirmed training used particular UCSD, Avenue, UR Fall, IMVIA and MOT20 subsets, with one provisional office negative in an older fall experiment. Synthetic clips support tests and a fallback code path. Their use in saved audited models was not verified.

The current main app runs appearance reconstruction, sequence reconstruction and motion scoring. The fall and person-crop models are trained research experiments. The project is at a **working local review prototype stage**, with office accuracy, semantic event recognition and security readiness pending. The immediate next step is to freeze a human-reviewed office evaluation, then compare calibrated detectors without changing the held-out data.

**Version addendum:** Pydantic 2.14.4, Starlette 1.10.0, openpyxl 3.1.5 for previous reports, Node Playwright 1.65.1 in the previously used browser tooling. No Python Playwright was found. Additional evidence: requirements-lock.txt, frontend/web/package-lock.json, docs/office-video-review.md, tests/, reports/Complete_Dataset_and_Label_Analysis.xlsx and named artifacts throughout the report.
