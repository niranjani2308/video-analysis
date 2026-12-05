# Video Anomaly Detection — Rule engine design

**Phase 1 · Design for offline uploaded recordings · Approval pending**

## 1. Current system and decision logic

React/TypeScript/Vite is the main review interface. Streamlit/Plotly remains available for research review. FastAPI/Pydantic handles offline uploads and analysis, SQLAlchemy/SQLite stores results and reviews, OpenCV decodes and samples the original, PyTorch/NumPy scores frames, and OpenCV/FFmpeg provide evidence and playback. The predictor targets 5 FPS and RGB 128 × 128 with pixel values scaled to [0, 1]. The extractor computes recording-relative seconds from frame index divided by reported FPS, with a 30 FPS fallback for invalid metadata. Timestamps have millisecond representation, with temporal resolution limited by sampling and source timing.

| Existing algorithm | How it works | What it can establish |
|---|---|---|
| Spatial convolutional Autoencoder | Encode and reconstruct each frame independently. Average pixel/channel reconstruction error (normally MSE, configurable MAE). | Whole-frame appearance deviation from learned examples. |
| ConvLSTM spatiotemporal Autoencoder | Encode and reconstruct overlapping frame sequences. Runtime uses stride one and the checkpoint's sequence length (eight in the standard training setup). Repeat the last frame when input is shorter than a window. Average each real frame's reconstruction errors over covering windows. | Whole-frame deviation informed by temporal patterns. |
| Frame differencing | Mean absolute pixel change between consecutive sampled frames, with zero for the first frame. The class supports MSE, while upload scoring uses MAE. Motion confirmation keeps runs with at least two consecutive threshold exceedances by default, including onset. | Image change, including from lighting, camera motion and ordinary activity. |
| Thresholding | Flag at score ≥ threshold. Spatial training defaults to the 95th percentile of normal validation errors and also supports a z-score cutoff. ConvLSTM training uses the normal validation 95th percentile. Neural inference uses a supplied override or checkpoint cutoff, with 0.02 fallback when absent. Motion uses the selected Ped1, Ped2 or Avenue profile or an override. | Candidate flags for one model/profile. Raw scores have different scales and lack incident probability semantics. |
| Event grouping | Group contiguous flags, merge when the last-to-next flagged timestamp gap is ≤ 0.8 s, and include intervening unflagged samples in the merged statistics. The runtime 0.4 s minimum applies only to single-sample clusters. Two flags about 0.2 s apart can survive. Keep interval, mean, peak, peak sample and evidence JPEG. | Candidate intervals, including possible fragments and intervening normal footage. The YAML values of 1.0 s for minimum duration and merge gap are not passed into the runtime detector. |
| Presentation and human review | React reports an empty timeline or ≥95% flagged samples as inconclusive. The backend stores events and supports unreviewed, confirmed, false alert and uncertain statuses with optional notes. The exact-byte hash lookup returns sampled observations from one reviewed recording. Reanalysis via the React action creates a separate run referencing the same media. | Reviewable anomalies, plus recording-specific observations. The active path has no semantic context engine, severity rules or external alert dispatch. |

Sources: [API entry points](../../backend/src/api/main.py), [analysis service](../../backend/src/api/analysis.py), [runtime predictor](../../backend/src/engine/inference/predictor.py), [frame extractor](../../backend/src/engine/preprocessing/frame_extractor.py), [spatial scorer](../../backend/src/engine/inference/anomaly_scorer.py), [temporal scorer](../../backend/src/engine/inference/temporal_scorer.py), [motion model](../../backend/src/engine/models/statistical_baseline.py), [motion settings](../../configs/motion_alerts.json), [event detector](../../backend/src/engine/inference/event_detector.py), [result UI](../../frontend/web/src/main.tsx).

### False positives and evidence limits

- The street CCTV review had 387/387 samples above a UCSD-calibrated cutoff. The same recording contains routine pedestrians, vehicle movements, a black opening and a closing title card. The run could not localize an incident. The threshold was derived from a different scene.
- The separate Ped2 false-alert audit for the two-scene spatial checkpoint found 11 unmatched candidates, including fragments of already-matched incidents and fully out-of-label intervals. Fifty-five of 180 normal-labeled samples exceeded the scene cutoff in that audit. Reconstruction errors highlighted pedestrian outlines and crowds. All audited peak frames still crossed the threshold when sourced from the TIFFs. The report identified limited calibration coverage and left causal attribution open.
- In the motion confirmation experiment, one-frame scoring versus two-frame confirmation produced matched events / false alerts of 10/5 → 10/3 on Ped1, 7/7 → 7/7 on Ped2, and 4/2 → 4/1 on the Avenue subset. Three-frame confirmation reduced Ped2 false alerts to 3 and matches to 6. Tune recall and false alerts jointly.
- The independent fall pilot located two staged test falls and produced 32 unverified candidates on roughly 90 seconds of office footage. That review supplies no verified office precision estimate. The fall pilot and MOT20 person/background crop classifier are outside ordinary upload inference.
- Shadows, exposure changes, reflections, camera shake, edits, occlusion and intentional posture changes should be tested as hard negatives. A whole-frame score cannot attribute change to a person or distinguish missing observations from inactivity.

Sources: [office review notes](../../docs/office-video-review.md), [Ped2 false-alert audit](../../reports/UCSD_Ped2_False_Alert_Root_Cause.html), [motion confirmation experiment](../../reports/False_Alert_Confirmation_Experiment.json), [continuous fall evaluation](../../reports/Continuous_Fall_Evaluation.json).

## 2. Available labels and activity framework

| Source | Available label evidence | Limits for rule design |
|---|---|---|
| UCSD Ped1/Ped2 | Normal training footage and timed anomaly ground truth. Ped2 has local subtype labels such as biker/cart, skater/vehicle and vehicle. Ped1 has generic anomaly windows in the local pipeline. | Suitable for outdoor deviation benchmarks. Label presence does not give the existing models subtype recognition. |
| CUHK Avenue local subset | Normal training pool and test masks converted to anomaly intervals. | Local interval use is generic. Subtypes and office transfer remain unverified. |
| UR Fall, IMVIA, GMDCSA24 | UR Fall staged fall/daily activity clip labels. IMVIA staged onset/end annotations and non-fall reference. GMDCSA24 is present as supplemental fall material. | Confirm GMDCSA24 label coverage and provenance before use. Staged falls do not establish real-office or everyday-lowering performance. |
| MOT20-01, CAVIAR lobby, Edinburgh office subset | MOT20 supplies person boxes and anonymous tracks. CAVIAR supplies annotated tracks and staged scenarios. The Edinburgh office adapter preserves coarse source labels such as standing-or-walking, sitting, group interaction and possible fall where supplied. | Coverage varies by source and visibility. Boxes and coarse activity labels do not establish identity, authorization or exhaustive occupancy. |
| Workplace samples, reviewed observations and synthetic clips | Provisional office labels and time-point observations for exact reviewed media. Synthetic clips have programmed normal and anomaly windows. | Pending observations require review. Synthetic intervals support pipeline checks. |

Sources: [dataset audit](../../reports/Video_Anomaly_Detection_Complete_Project_Walkthrough.md), [office annotation taxonomy and adapters](../../scripts/prepare_office_annotations.py), [reviewed observations](../../configs/reviewed_video_activities.json), [CAVIAR manifest](../../data/raw/workplace_public/caviar_lobby/manifest.json), [GMDCSA24 manifest](../../data/raw/workplace_public/gmdcsa24/manifest.json).

Keep activity observation, policy significance, severity and review status as separate fields. Allow overlapping observations per anonymous recording-local track. Preserve raw labels and provenance when mapping to the office taxonomy.

| Classification | Decision and example | Required capability for automatic classification |
|---|---|---|
| Normal | A supported activity fits configured expectations. Walking in a walkway, seated desk work, standing, bending, kneeling, sitting down and standing up can all be routine. | Person/pose/action evidence or human verification, with relevant context where needed. A low anomaly score means no deviation flagged by that detector. |
| Abnormal | Sufficient observable evidence meets an explicit policy criterion. A supported possible fall after an apparent loss of support, or a crossing into a configured review zone, remains a candidate for human review. | Validated temporal fall recognition, or full-frame person tracking and zone geometry. Access status requires an independent record. |
| Context-dependent | The observation is supported and significance depends on policy. Running in an exercise area may be normal. Running in a designated corridor could meet a review rule. Public-road vehicles and vehicles inside a pedestrian-only zone can have different significance. After-hours presence needs a trusted recording clock and schedule. | Validated action or object recognition/tracking, plus scene, zone and schedule as applicable. Until policy resolves the observation, retain context-dependent status. |
| Uncertain | The actor, activity, time or supporting visibility is insufficient or contradictory. A high reconstruction score, ambiguous lowering or an occluded crossing belongs here. | Missing or conflicting evidence stays explicit. A human can resolve it if the recording provides sufficient evidence. |

**Availability.** Today ordinary uploads support generic appearance, temporal or motion deviation and, for matching bytes, previously recorded observations. Walking, running, posture, interaction and object-handling labels are unavailable as general automatic outputs. Possible fall has an offline research pilot. Altercation needs validated multi-person action evidence. Unattended object and asset movement need persistent object tracks, explicit rules and suitable labels. After-hours presence needs validated occupancy evidence and a recording clock. Smoke/fire cues and camera obstruction require dedicated, independently evaluated visual quality or hazard signals. Keep each semantic rule disabled until its required inputs are validated.

## 3. Proposed architecture and missing behavior

Run a deterministic, versioned policy evaluator over one completed offline recording. Start with a replay of saved timelines and event metadata. Once approved and validated, richer recognizers can contribute timestamped observations through a separately agreed interface.

~~~text
Recording + timestamps + score stream + optional verified recognizer observations
                     + versioned scene policy and calibration
     -> assess observable coverage and calibration applicability
     -> classify observations and evaluate context
     -> evaluate temporal conditions per subject, zone and rule
     -> consolidate incident candidates
     -> assign review priority and record reasons and evidence
     -> human review
~~~

Logical inputs are recording identity and run ID, source duration, timestamp provenance and gaps, model/checkpoint and preprocessing version, raw scores and threshold origin, optional track/pose/action/object observations, and policy version. A policy profile specifies recording source/scene, camera geometry and zone version, allowed activities, trusted timezone and schedule where required, rule-specific duration and continuity limits, applicability constraints, severity, and calibration version. Missing inputs yield typed unknowns. Resolve overlapping policies using explicit precedence (zone-specific over scene-wide, then explicit rule priority). Conflicting equal-priority rules yield uncertainty and a recorded configuration reason. Keep diagnostics and per-rule decisions for replay. The proposed logical records do not define an API or database schema.

## 4. Algorithm definitions

All thresholds, time windows and persistence requirements below are proposed parameters to validate. Each output carries a reason and provenance, including paths that return unknown or suppress a candidate.

### A. Activity evidence classification

**Purpose and inputs.** Map reviewed or validated observations into the activity taxonomy. Use raw label, provenance, track ID, observed interval, recognizer version, class-specific coverage and confidence where available.

~~~text
if observation is missing, unsupported, conflicting or below its validated gate:
    return uncertain with reason and any generic deviation evidence
map supported label to taxonomy and preserve original label and provenance
if significance requires site policy: return context_dependent for policy evaluation
if evidence meets a validated hazard rule: return candidate abnormal
if observation is supported and policy permits it: return normal
return uncertain
~~~

**Output and example.** Activity plus initial significance, timestamps, subject and provenance. A verified seated posture can coexist with desk work. A high motion value yields unidentified deviation. **Limit and status.** Current static hash lookup and annotation taxonomy are reusable references. General classification is future work and requires independently validated recognizers per activity.

### B. Environment and policy evaluation

**Purpose and inputs.** Evaluate supported activities using the versioned scene, camera zone, trusted capture time, approved schedule and explicit rules.

~~~text
select applicable enabled rules by scene, zone and activity
if required zone geometry, track continuity or trusted capture time is absent:
    return unresolved with missing inputs
if rule is crossing: require observed sides of the boundary on the same track
if rule uses a schedule: convert capture time plus media offset to policy timezone
evaluate predicates and resolve precedence; emit normal, abnormal or unresolved
~~~

**Output and example.** Rule verdict, context facts and missing prerequisites. A person seen on both sides of a configured doorway may create a crossing review. A track first seen inside supports presence only. An unknown capture time leaves after-hours unresolved. **Limit and status.** Future. Zones must align with the source view, camera moves invalidate geometry, and schedules need explicit handling of timezone offsets and ambiguous local times. Authorization needs separate verified access evidence.

### C. Temporal persistence and activity transitions

**Purpose and inputs.** Evaluate ordered timestamped samples or track observations using a rule-specific maximum evidence gap, onset and recovery thresholds, supported duration and optional ordered stages.

~~~text
for each subject and rule in source time order:
    break or mark incomplete on a cut, discontinuity or excessive evidence gap
    open pending episode at first valid onset cue
    accumulate supported elapsed time only across adjacent valid observations
    promote when rule gates pass (duration or required ordered stages)
    end on recovery or rule-specific off-threshold persistence
    at recording end, retain open episode as right-truncated
~~~

**Output and example.** First/last supported times, onset and recovery cues, observed duration and gaps. A possible-fall rule could require an observed rapid downward transition, evidence of lost support and a compatible post-transition posture, while preserving a review candidate when a clip ends immediately after credible transition cues. Sitting into visible chair support provides contradictory evidence for that rule. **Limit and status.** Motion run confirmation and generic event grouping already exist. Timestamp-based supported duration, hysteresis and activity transitions are future work. Pose/track evidence and higher sampling may be needed for short transitions.

### D. Calibration and confidence evaluation

**Purpose and inputs.** Compare a score only with its applicable model/scene/preprocessing calibration, and evaluate semantic confidence independently. Use threshold origin, validation score distributions where available, calibrated per-class confidence where available, and observation quality.

~~~text
if a compatible validated profile exists:
    compute exceedance and optional normal-reference percentile
else:
    preserve raw score and mark calibration out_of_scope or unknown
if semantic confidence is calibrated for this class and scene:
    apply its validated quality and confidence gates
else:
    record semantic confidence as unknown
emit score evidence, applicability and semantic confidence independently
~~~

**Output and example.** Score, cutoff, comparison, calibration status and separate confidence. A 99th normal-reference percentile indicates a rare score under that reference. An office upload with only a UCSD profile can retain its generic score evidence and an out-of-scope reason. **Limit and status.** Thresholding exists. Applicability tracking, percentiles at inference and semantic confidence handling are future work. Percentiles and raw logits cannot be interpreted as incident probabilities. User overrides and fallback cutoffs require explicit provenance.

### E. False-positive and coverage assessment

**Purpose and inputs.** Detect unreliable runs and screen candidate intervals using valid sample coverage, flagged fraction, score evidence, optional cut/visibility cues, conflicting observations and policy allowances.

~~~text
if coverage is inadequate or generic score flags saturate the usable recording:
    mark generic localization inconclusive and retain diagnostic evidence
for each candidate:
    trim or split at known invalid spans and cuts
    record any supported nuisance or normal explanation
    suppress an isolated generic candidate only under a validated filter
    preserve independent qualified semantic evidence and unresolved safety cues
return candidates, suppressed decisions and coverage diagnostics
~~~

**Output and example.** A promotional title card with validated cut evidence becomes a diagnostic, while independent evidence before the cut can still be reviewed. A brief unexplained score spike can be logged with a suppression reason. **Limit and status.** UI saturation handling and motion persistence exist. Central coverage assessment and cue-based suppression are future work. Lighting, shake and cuts require learned or measured indicators before automated attribution. Validate against short true events.

### F. Incident consolidation and retry deduplication

**Purpose and inputs.** Prevent duplicate candidate delivery while preserving distinct events. Use stable recording identity, camera, rule family, subject and zone where known, temporal overlap/continuity, evidence anchors and ruleset version.

~~~text
process candidates in stable order; partition by recording, camera and compatible rule/subject/zone
if same incident has corroborated overlap or allowed continuity without a cut or recovery:
    consolidate and preserve each contributing interval and reason
else:
    create a distinct incident; ambiguous links may be recorded for review
assign deterministic replay key from normalized inputs and contributing anchors
on retry reuse existing incident by replay key; link distinct rule-version runs separately
~~~

**Output and example.** One incident with multiple supporting score windows for the same continuous episode. Two people falling in overlapping intervals remain distinct when their tracks differ. Generic candidates without subject evidence can consolidate within their own stream; avoid merging named events on temporal proximity alone. **Limit and status.** Current gap merging exists and event IDs are generated per result. Stable deduplication is future work. Track fragmentation needs corroboration. Any eventual persisted idempotence needs atomic uniqueness and preservation of prior review history.

### G. Review severity and human verification

**Purpose and inputs.** Prioritize offline review from verified predicates, potential impact, evidence strength, coverage and policy. Use independent severity and review status.

~~~text
if safety-critical cue has sufficient direct support: priority = high
else if plausible safety cue or configured rule match needs adjudication: priority = medium
else: priority = low for generic deviation or diagnostic review
if rule has explicit critical priority and validated critical predicates with reviewable evidence:
    priority = critical
set initial review = unreviewed
reviewer inspects clip and policy, then confirms, dismisses or marks uncertain with a reason
~~~

**Output and example.** A supported possible fall can be high-priority for prompt review. High motion alone stays low. A plausible obscured fall can be medium and uncertain. Human confirmation of a generic candidate confirms observed deviation only unless the reviewer records separately supported activity evidence. Reviewers inspect lead-in and aftermath, relevant scene settings and alternatives. Record disposition, rationale, reviewer identifier, review time, version and amendments. Evidence gaps route to uncertain. **Limit and status.** Review statuses and notes exist. Severity, review audit history and explicit evidence requirements are future work. Priorities are review queue states and do not trigger external notifications.

### H. Reason derivation and evidence alignment

**Purpose and inputs.** Produce reproducible explanations and review evidence from evaluated predicates, source timing, provenance and media availability.

~~~text
for each decision:
    store rule ID/version, passed/failed/unknown predicates, values, units and thresholds
    attach model/calibration provenance and supporting sample times/frame indices
    record first/last supported time, sampled peak, evidence clip range and uncertainty
    verify clip and still map to source; if unavailable, mark missing evidence
    render plain-language reason from supported predicates only
~~~

**Output and example.** “Motion exceeded the selected threshold in successive samples from 12.0 to 12.4 s. Activity unidentified.” A crossing explanation includes the zone and observed sides. Keep recording-relative offsets and source frame indices, observed and display clip ranges, source timestamp method, sample cadence, dropped spans and media references. Include configurable pre/post context clamped to the source. Prefer presentation timestamps when available and validated. Mark frame-rate-derived timings as approximate where appropriate, especially with variable frame rate. Wall time requires trusted capture date, offset and timezone. Keep explanations and original evidence linked to the run, with review availability and provenance. **Limit and status.** Current timing, peak stills, original-size stills and on-demand clips exist. Structured reasons, source-clock validation and evidence completeness are future work. Peak frame may depict background change, so supporting semantic frames can differ.

## 5. Dependencies and recommended implementation sequence

1. **After approval, specify replay fixtures and decision vocabulary.** Rules work can start from saved generic timelines, reviewed observations and benchmark intervals. Freeze baseline outputs and annotate assumptions about score/clock provenance. Use additive, internal replay outputs to evaluate rules before considering application integration.
2. **Evaluate generic rules offline.** Prototype calibration applicability, coverage/saturation, temporal behavior, grouping/deduplication, evidence reasons and review severity without requiring new recognizers. Compare against current event grouping and motion confirmation on the same recordings. Verify edge cases for threshold equality, one-sample spikes, irregular timestamps, cuts, end-of-recording, repeated inference and distinct nearby incidents.
3. **Agree deliverables with Tab 1.** Tab 1 owns dataset sourcing/annotation, model work and backend integration. Request frozen camera/session/participant splits where feasible, source clocks and frame mapping, vetted scene labels, hard negatives, recognizer capabilities by class and environment, anonymous track and visibility outputs, and held-out calibration evidence. Start with one validated named rule, such as a fall candidate or boundary crossing, when its prerequisites are met. Keep the rest disabled.
4. **Agree presentation with Tab 2.** Tab 2 owns frontend behavior. Provide the review vocabulary for generic flags, named candidates, inconclusive results, severity, evidence gaps and reason codes. Coordinate timeline seeking, original evidence, notes and disposition so the UI can express uncertainty. Final field exposure and integration need separate approval and coordination with both tabs.
5. **Set release gates before tuning and review them before integration.** Use one-to-one event matching with a documented overlap/onset tolerance. Report event recall/precision, false alerts per evaluated hour, duplicate alerts per incident, boundary/seek accuracy, inconclusive coverage and review workload by scene and rule. Keep unmatched extra fragments visible in metrics. Freeze splits before tuning and reserve held-out office recordings with short positives, occlusion, routine lowering, cuts and domain shift. Require agreed minimum recall and maximum false alerts per hour plus evidence and retry checks before enabling a rule in ordinary upload review.

Source inspection and existing reports informed this design. Benchmark results were not rerun and no office performance claim is inferred. This Phase 1 deliverable contains design and pseudocode only.

