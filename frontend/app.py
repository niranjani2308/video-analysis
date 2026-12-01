"""Interactive Streamlit dashboard for Intelligent Video Anomaly Detection."""
import os
import glob
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from backend.api.db import SessionLocal, init_db, VideoRecord, EventRecord
from backend.src.inference.predictor import VideoAnomalyPredictor
from backend.src.ingestion.video_loader import VideoLoader

st.set_page_config(
    page_title="Video Anomaly Detection System",
    page_icon="📹",
    layout="wide"
)

init_db()

st.title("📹 Intelligent Video Anomaly Detection System")
st.markdown(
    """
    *Unsupervised video anomaly analysis using Convolutional Autoencoder and Spatio-Temporal ConvLSTM reconstruction error.*
    **Notice**: Anomalies represent deviations from learned normal motion patterns, not proof of wrongdoing or danger.
    """
)

# Sidebar
st.sidebar.header("Navigation & Model")
page = st.sidebar.radio("View", ["Video Analysis & Review", "System & Model Status"])

MODEL_OPTIONS = {
    "ConvAutoencoder (Spatial)": "experiments/checkpoints/best_autoencoder.pt",
    "SpatioTemporalAutoencoder (ConvLSTM)": "experiments/checkpoints/best_conv_lstm.pt",
}
available_models = {k: v for k, v in MODEL_OPTIONS.items() if os.path.exists(v)}

if not available_models:
    CHECKPOINT_PATH = MODEL_OPTIONS["ConvAutoencoder (Spatial)"]
    st.sidebar.error("⚠️ No model checkpoints found. Please run training first.")
else:
    selected_model_name = st.sidebar.selectbox("Inference Model", list(available_models.keys()))
    CHECKPOINT_PATH = available_models[selected_model_name]
    st.sidebar.success(f"✅ Loaded: {selected_model_name}")

TIMELINE_DIR = "data/processed/timelines"
os.makedirs(TIMELINE_DIR, exist_ok=True)


def get_all_videos():
    db = SessionLocal()
    videos = db.query(VideoRecord).order_by(VideoRecord.created_at.desc()).all()
    data = [
        {
            "id": v.id,
            "name": v.file_name,
            "path": v.file_path,
            "status": v.status,
            "duration_sec": v.duration_sec,
            "fps_throughput": v.fps_throughput,
            "created_at": v.created_at.strftime("%Y-%m-%d %H:%M")
        }
        for v in videos
    ]
    db.close()
    return data


def save_timeline_cache(video_id: str, timeline: list, threshold_used: float):
    path = os.path.join(TIMELINE_DIR, f"{video_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"threshold_used": threshold_used, "timeline": timeline}, f)


def load_timeline_cache(video_id: str):
    path = os.path.join(TIMELINE_DIR, f"{video_id}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def analyze_video_direct(video_path: str, video_id: str, checkpoint_path: str):
    """Direct analysis runner within dashboard session."""
    db = SessionLocal()
    video = db.query(VideoRecord).filter(VideoRecord.id == video_id).first()
    if not video:
        db.close()
        return None

    try:
        video.status = "processing"
        db.commit()

        predictor = VideoAnomalyPredictor(checkpoint_path=checkpoint_path)
        result = predictor.analyze_video(video_path=video_path, video_id=video_id)

        video.status = "completed"
        video.threshold_used = result.threshold_used
        video.fps_throughput = result.fps_throughput
        video.duration_sec = result.metadata.duration_sec
        video.fps = result.metadata.fps

        save_timeline_cache(video_id, result.timeline, result.threshold_used)

        db.query(EventRecord).filter(EventRecord.video_id == video_id).delete()
        for evt in result.events:
            rec = EventRecord(
                id=evt.event_id,
                video_id=video_id,
                start_sec=evt.start_sec,
                end_sec=evt.end_sec,
                duration_sec=evt.duration_sec,
                peak_score=evt.peak_score,
                mean_score=evt.mean_score,
                peak_timestamp_sec=evt.peak_timestamp_sec,
                peak_frame_index=evt.peak_frame_index,
                evidence_frame_path=evt.evidence_frame_path,
                review_status="unreviewed",
                review_note=""
            )
            db.add(rec)

        db.commit()
        db.close()
        return result
    except Exception as e:
        video.status = "failed"
        video.error_message = str(e)
        db.commit()
        db.close()
        raise e


def register_and_analyze_clip(clip_path: str, v_id: str, checkpoint_path: str):
    db = SessionLocal()
    existing = db.query(VideoRecord).filter(VideoRecord.id == v_id).first()
    if not existing:
        loader = VideoLoader()
        meta = loader.validate_file(clip_path)
        rec = VideoRecord(
            id=v_id,
            file_name=os.path.basename(clip_path),
            file_path=clip_path,
            duration_sec=meta.duration_sec,
            fps=meta.fps,
            status="uploaded"
        )
        db.add(rec)
        db.commit()
    db.close()
    return analyze_video_direct(clip_path, v_id, checkpoint_path)


if page == "Video Analysis & Review":
    tab_upload, tab_review = st.tabs(["📤 Upload & Analyze", "🔍 Timeline & Evidence Review"])

    with tab_upload:
        st.subheader("Upload Video File")
        uploaded_file = st.file_uploader(
            "Choose an MP4, AVI, or MOV video file",
            type=["mp4", "avi", "mov"]
        )

        if uploaded_file is not None:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.write(f"**Filename**: {uploaded_file.name} ({uploaded_file.size / (1024*1024):.2f} MB)")
            with col2:
                if st.button("🚀 Process & Ingest Video", key="btn_ingest"):
                    save_dir = "data/raw/uploads"
                    os.makedirs(save_dir, exist_ok=True)
                    video_id = f"vid_{os.urandom(4).hex()}"
                    dest_path = os.path.join(save_dir, f"{video_id}_{uploaded_file.name}")
                    with open(dest_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    try:
                        loader = VideoLoader()
                        metadata = loader.validate_file(dest_path)

                        db = SessionLocal()
                        record = VideoRecord(
                            id=video_id,
                            file_name=uploaded_file.name,
                            file_path=dest_path,
                            duration_sec=metadata.duration_sec,
                            fps=metadata.fps,
                            status="uploaded"
                        )
                        db.add(record)
                        db.commit()
                        db.close()

                        st.success(f"Video validated successfully! ID: `{video_id}`. Analyzing...")
                        with st.spinner("Running anomaly inference & event detection..."):
                            analyze_video_direct(dest_path, video_id, CHECKPOINT_PATH)
                        st.success("Analysis complete! Switch to the 'Timeline & Evidence Review' tab.")
                        st.rerun()
                    except Exception as err:
                        st.error(f"Ingestion/Analysis failed: {err}")

        # UCSDped2 Real Benchmark Clips
        ucsd_test_clips = sorted(glob.glob("data/raw/ucsd_ped2/test/*.mp4"))
        if ucsd_test_clips:
            st.markdown("---")
            st.subheader("Analyze UCSDped2 Test Clip (Real Surveillance Benchmark)")
            ucsd_map = {os.path.basename(p): p for p in ucsd_test_clips}
            col_u1, col_u2 = st.columns([2, 1])
            with col_u1:
                chosen_ucsd = st.selectbox("Choose UCSDped2 test video", list(ucsd_map.keys()))
            with col_u2:
                st.write("")
                st.write("")
                if st.button("🔍 Analyze UCSDped2 Clip", key="btn_ucsd_analyze"):
                    clip_path = ucsd_map[chosen_ucsd]
                    v_id = f"ucsd_{os.path.splitext(chosen_ucsd)[0]}"
                    with st.spinner(f"Analyzing {chosen_ucsd}..."):
                        register_and_analyze_clip(clip_path, v_id, CHECKPOINT_PATH)
                    st.success(f"Analyzed {chosen_ucsd}! Open 'Timeline & Evidence Review'.")
                    st.rerun()

        # Synthetic quick test clips
        st.markdown("---")
        st.subheader("Or Select Synthetic Benchmark Clip")
        benchmarks = [
            ("Normal Smooth Orbit", "data/raw/benchmark_test/test_normal_smooth.mp4"),
            ("Erratic Motion Anomaly", "data/raw/benchmark_test/test_erratic_motion.mp4"),
            ("Box Intruder Anomaly", "data/raw/benchmark_test/test_box_intruder.mp4"),
        ]
        cols = st.columns(len(benchmarks))
        for i, (label, b_path) in enumerate(benchmarks):
            with cols[i]:
                if os.path.exists(b_path):
                    st.write(f"**{label}**")
                    if st.button(f"Analyze {os.path.basename(b_path)}", key=f"btn_bench_{i}"):
                        v_id = f"bench_{os.path.basename(b_path).split('.')[0]}"
                        with st.spinner("Analyzing benchmark video..."):
                            register_and_analyze_clip(b_path, v_id, CHECKPOINT_PATH)
                        st.success(f"Analyzed {label}!")
                        st.rerun()

    with tab_review:
        videos = get_all_videos()
        if not videos:
            st.info("No videos available. Please upload or analyze a video first.")
        else:
            options = {f"{v['name']} ({v['id']}) - Status: {v['status']}": v for v in videos}
            selected_label = st.selectbox("Select Video to Review", list(options.keys()))
            selected_video = options[selected_label]
            v_id = selected_video["id"]

            db = SessionLocal()
            v_record = db.query(VideoRecord).filter(VideoRecord.id == v_id).first()
            events = db.query(EventRecord).filter(EventRecord.video_id == v_id).order_by(EventRecord.start_sec.asc()).all()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Duration", f"{v_record.duration_sec:.1f} s")
            c2.metric("FPS", f"{v_record.fps:.1f}")
            c3.metric("Throughput", f"{v_record.fps_throughput or 0:.1f} FPS")
            c4.metric("Candidate Events", len(events))

            file_exists = os.path.exists(v_record.file_path)
            if file_exists:
                st.subheader("Video Playback")
                st.video(v_record.file_path)
            else:
                st.warning(f"Video file not found on disk: `{v_record.file_path}`")

            # Timeline chart (use cached timeline if available; otherwise compute if file exists)
            st.subheader("Anomaly Score Timeline")
            cached = load_timeline_cache(v_id)
            if cached is not None:
                timeline_rows = cached["timeline"]
                threshold_used = cached["threshold_used"]
            elif file_exists and os.path.exists(CHECKPOINT_PATH):
                predictor = VideoAnomalyPredictor(checkpoint_path=CHECKPOINT_PATH)
                analysis = predictor.analyze_video(v_record.file_path, video_id=v_id)
                timeline_rows = analysis.timeline
                threshold_used = analysis.threshold_used
                save_timeline_cache(v_id, timeline_rows, threshold_used)
            else:
                timeline_rows = []
                threshold_used = v_record.threshold_used or 0.0

            if timeline_rows:
                df_timeline = pd.DataFrame(timeline_rows)
                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=df_timeline["timestamp_sec"],
                    y=df_timeline["score"],
                    mode="lines+markers",
                    name="Reconstruction Error",
                    line=dict(color="#1f77b4", width=2),
                    marker=dict(size=4)
                ))

                fig.add_hline(
                    y=threshold_used,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Threshold ({threshold_used:.5f})",
                    annotation_position="bottom right"
                )

                for evt in events:
                    fig.add_vrect(
                        x0=evt.start_sec,
                        x1=evt.end_sec,
                        fillcolor="rgba(255, 0, 0, 0.2)",
                        layer="below",
                        line_width=1,
                        annotation_text=f"{evt.id} ({evt.review_status})",
                        annotation_position="top left"
                    )

                fig.update_layout(
                    xaxis_title="Time (seconds)",
                    yaxis_title="Reconstruction Error (MSE)",
                    hovermode="x unified",
                    height=350,
                    margin=dict(l=40, r=40, t=20, b=40)
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No frame score timeline available for this record.")

            # Re-analyze button with currently selected model
            if file_exists and os.path.exists(CHECKPOINT_PATH):
                if st.button("🔄 Re-analyze With Selected Sidebar Model", key=f"reanalyze_{v_id}"):
                    with st.spinner("Re-analyzing video..."):
                        analyze_video_direct(v_record.file_path, v_id, CHECKPOINT_PATH)
                    st.success("Re-analysis complete!")
                    st.rerun()

            st.subheader("Candidate Anomaly Events & Human Review")
            if not events:
                st.success("No anomalies flagged above threshold in this video.")
            else:
                for evt in events:
                    with st.expander(f"⚠️ Event `{evt.id}` [{evt.start_sec:.2f}s - {evt.end_sec:.2f}s] — Status: **{evt.review_status.upper()}**", expanded=True):
                        col_img, col_info, col_act = st.columns([1, 1, 1])

                        with col_img:
                            st.write("**Peak Evidence Frame**")
                            if os.path.exists(evt.evidence_frame_path):
                                img = Image.open(evt.evidence_frame_path)
                                st.image(img, use_container_width=True, caption=f"Peak at {evt.peak_timestamp_sec:.2f}s (Frame #{evt.peak_frame_index})")
                            else:
                                st.write("Evidence snapshot not found.")

                        with col_info:
                            st.write("**Event Metrics**")
                            st.write(f"- **Start**: `{evt.start_sec:.2f}s`")
                            st.write(f"- **End**: `{evt.end_sec:.2f}s`")
                            st.write(f"- **Duration**: `{evt.duration_sec:.2f}s`")
                            st.write(f"- **Peak Score**: `{evt.peak_score:.5f}`")
                            st.write(f"- **Mean Score**: `{evt.mean_score:.5f}`")

                        with col_act:
                            st.write("**Human Review Decision**")
                            review_choice = st.radio(
                                f"Label for {evt.id}",
                                ["unreviewed", "confirmed", "false_alert", "uncertain"],
                                index=["unreviewed", "confirmed", "false_alert", "uncertain"].index(evt.review_status),
                                key=f"status_{evt.id}"
                            )
                            review_note = st.text_input(
                                "Review Notes / Reason",
                                value=evt.review_note or "",
                                key=f"note_{evt.id}"
                            )

                            if st.button(f"Save Review for {evt.id}", key=f"save_{evt.id}"):
                                evt.review_status = review_choice
                                evt.review_note = review_note
                                db.commit()
                                st.success(f"Updated {evt.id} to '{review_choice}'!")
                                st.rerun()

                st.markdown("---")
                st.subheader("Export Event Metadata")
                events_data = [
                    {
                        "event_id": e.id,
                        "video_id": e.video_id,
                        "start_sec": e.start_sec,
                        "end_sec": e.end_sec,
                        "duration_sec": e.duration_sec,
                        "peak_score": e.peak_score,
                        "mean_score": e.mean_score,
                        "peak_timestamp_sec": e.peak_timestamp_sec,
                        "peak_frame_index": e.peak_frame_index,
                        "review_status": e.review_status,
                        "review_note": e.review_note,
                    }
                    for e in events
                ]
                df_export = pd.DataFrame(events_data)

                col_exp1, col_exp2 = st.columns(2)
                with col_exp1:
                    csv_bytes = df_export.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Events as CSV",
                        data=csv_bytes,
                        file_name=f"{v_id}_events.csv",
                        mime="text/csv"
                    )
                with col_exp2:
                    json_bytes = json.dumps(events_data, indent=2).encode("utf-8")
                    st.download_button(
                        label="📥 Download Events as JSON",
                        data=json_bytes,
                        file_name=f"{v_id}_events.json",
                        mime="application/json"
                    )

            db.close()

elif page == "System & Model Status":
    st.subheader("System & Model Architecture Status")
    st.markdown(
        """
        - **Models Supported**:
          - `ConvAutoencoder` (4 Conv2d + 128-dim bottleneck + 4 ConvTranspose2d)
          - `SpatioTemporalAutoencoder` (Spatial Encoder + 2-layer ConvLSTM + Spatial Decoder)
        - **Inputs**: 128x128 RGB Normalized [0, 1] frames sampled at 5 FPS
        - **Anomaly Criterion**: Reconstruction Error (MSE per frame / sequence)
        - **Threshold Calibration**: 95th Percentile of normal validation footage error distribution
        - **Active Dataset**: UCSDped2 (`data/raw/ucsd_ped2/`) when available
        """
    )

    eval_report_path = "experiments/results/evaluation_report.json"
    if os.path.exists(eval_report_path):
        st.subheader("Held-out Benchmark Evaluation Results")
        with open(eval_report_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        df_metrics = pd.DataFrame([
            {"Model": k, **v} for k, v in eval_data.items() if isinstance(v, dict)
        ])
        st.dataframe(df_metrics, use_container_width=True)
