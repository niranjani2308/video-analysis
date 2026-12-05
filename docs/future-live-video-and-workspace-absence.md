# Future live video and workspace absence detection

## Scope and approval

**Current priority:** finish the offline, uploaded-video application. Verify office annotations, freeze independent validation and test recordings, improve false alerts and misses, validate any named activity, and complete upload, evidence, history, and review tests. See [the current application guide](office-video-review.md).

**Future scope:** support uploaded recordings and live office cameras in the same product. Candidate capabilities include continuous processing, real-time alerts, possible falls, restricted-area crossing, evidence capture, a live dashboard, multiple cameras, shared event history, and camera connection recovery. This document reserves those capabilities for a separate design review and implementation approval after the offline milestone.

## Reuse and architecture

| Area | Current component to preserve | Future addition |
|---|---|---|
| Input | FastAPI upload routes, file validation and local playback | Add a separate camera-source adapter with per-camera configuration, connection status, reconnect behavior and timestamp handling. Keep file analysis as a supported source. |
| Processing | OpenCV sampling, PyTorch models and existing temporal event grouping | Use a common timestamped frame contract. Run each live source independently with bounded buffering and backpressure. Validate any person, fall or tracking model offline before enabling it live. |
| Event rules | Saved candidates and human review | Add explicit rule evaluation for configured zones and eligible vacancy time. Keep model predictions, rule outcomes, and human decisions distinguishable. |
| Evidence | Event frames, clip exports and timeline seeking | Use a bounded rolling buffer for live pre/post-event evidence. Preserve source and camera timing. For long absences, retain representative evidence and supporting coverage records according to retention policy. |
| Storage and API | SQLite for local history and FastAPI APIs | Add versioned camera, zone, schedule and rule-event records. Start with SQLite for the local pilot and measure concurrency before revisiting storage. Separate durable state and notification delivery from the camera worker. |
| UI | React recording review and history | Add an optional live monitoring view after approval. Reuse event details, playback, status and review controls, with separate camera health and notification displays. |

Live fall alerts require independently validated activity evidence. Restricted-area monitoring should report a configured boundary crossing; authorization requires separate, verified permission information.

## Workspace absence requirement

Report **workspace vacancy**, meaning a configured region remained visibly unoccupied for longer than the configured eligible time. Default threshold: **60 minutes**, adjustable per region. This is a region-level observation. Separately authorized attendance or voluntary check-in data is needed for any individual availability question. Camera tracks should be anonymous and should never be used to infer an employee's identity or attendance.

| Configuration or output | Required behavior |
|---|---|
| Region | Define a named polygon per camera; record polygon version, view and zone ID. Validate the region after camera movement. |
| Schedule | Store applicable work hours, approved breaks, lunch and meetings as time-zone-aware exclusions. Support schedule exceptions. For recordings, require a known recording start time in the intended time zone before applying calendar exclusions. |
| Vacancy | Distinguish occupied, reliably vacant, excluded and visibility unknown. Count only continuous, observable vacancy during eligible time. An approved exclusion ends the eligible interval by default; start a fresh interval when eligibility resumes. |
| Visibility | Camera outage, missing frames, blocked view, or unreliable coverage must not add vacancy time. Close the verified interval at the last evidenced time and mark the interruption. Start a new interval when reliable observation resumes. Never count unknown time as empty. |
| Event | Save camera/source, region, start, end or open state, elapsed eligible duration, rule configuration version, reason, evidence, review status and separate delivery status. Use absolute clock time and recording-relative time when available. If a recording ends while vacancy continues, report the last observed time as an incomplete observation. |
| Notification | Trigger only after the configured duration is exceeded. Keep one event per continuous vacancy episode. Use a durable idempotency key based on source/camera, zone, rule version and vacancy start so retries, refreshes and reconnects cannot send duplicate notifications. |
| Human review | Support pending, confirmed, dismissed and uncertain states. Show whether the alert reflects verified visible vacancy, missing records, or a visibility interruption. Keep schedule/access metadata restricted to authorized roles. |

The initial continuous-eligibility behavior should be confirmed during the future approval review. A policy that pauses across breaks and resumes afterward is a distinct rule and must not be silently substituted.

## Historical and live feasibility

- **Recorded analysis:** feasible with reliable person localization throughout the region and a continuous recording long enough to exceed the configured threshold. The current uploader defaults to a **600-second maximum** in [video_loader.py](../backend/src/engine/ingestion/video_loader.py). A default 60-minute historical check requires a future long-recording or timestamped contiguous batch path. Never infer vacancy before recording began, across unverified file gaps, or after coverage ended. Keep historical notifications opt-in so importing footage does not send live alerts.
- **Live analysis:** feasible as a future monitor once person localization and camera health are validated. Use per-camera worker state, bounded buffering, reconnect recovery and timestamp continuity. A connection loss should raise a health state independent of vacancy. Measure capacity before enabling multiple cameras.
- **Current limitation:** the existing autoencoders and frame-difference model do not establish region occupancy. The MOT20 pilot classifies supplied crops; it does not localize people throughout an office frame. Introduce and validate a full-frame person detector and region association before enabling absence alerts. Review new package and camera protocol choices at approval.

## Dataset and validation needs

Collect authorized, timestamped office recordings from representative fixed cameras. Include empty and occupied zones, pass-throughs, distant or seated people, occlusion, camera shifts, outages, freezes and lighting changes. Collect enough continuous normal recordings and verified vacant stretches longer than the threshold. Label zone polygons, occupancy transitions, unknown-visibility intervals and approved exclusions. Use simulated timing tests for edge cases, and verify behavior with full-duration recordings before deployment. Do not train on attendance identities.

Split by camera or recording session before tuning. Report occupancy errors, event precision and recall, false alerts per monitored hour, time to notification, duplicate deliveries and resume behavior. Test an exact-threshold boundary, re-entry before and after the threshold, exclusions, partial recordings, overlapping zones, and reconnects. Use access controls, authorized media sources, minimal evidence retention and a documented human review process.

## Milestones and GitHub branch

1. Finish the offline release. Require documented office test results, supported activity coverage, known limitations, evidence playback and history validation before moving on.
2. Obtain separate approval for live monitoring and workspace absence. Agree on camera scope, privacy, schedule semantics and acceptance criteria.
3. At implementation start, cut a separate branch from the validated offline commit. Suggested name: **feature/live-video-and-workspace-absence**. Push implementation and tests to the project GitHub repository on that branch once work starts. Keep unapproved videos, credentials and local databases out of source control.
4. Implement historical vacancy against reviewed recordings first. Then pilot a single authorized live camera. Expand to multiple cameras only after validating health, notification deduplication, latency and review behavior.

This is a requirements document. No live detection, notifications or GitHub feature branch has been started.
