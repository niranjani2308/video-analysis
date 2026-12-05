"""Interactive Streamlit dashboard for Intelligent Video Anomaly Detection."""
import os
import glob
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from frontend.src.api_client import VideoAPI
from frontend.src.benchmark import render_benchmark

st.set_page_config(
    page_title="Video Anomaly Detection System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

api = VideoAPI()

st.markdown(
    """
    <style>
    .stApp { color-scheme: light dark; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1280px; padding-top: 3rem; }
    .workspace-title { margin: 0 0 1.1rem; padding-bottom: 1rem; border-bottom: 1px solid currentColor; }
    .workspace-title h1 { margin: 0; padding: 0; color: inherit; letter-spacing: -.045em; font-size: 2rem; }
    [data-testid="stRadio"] [role="radiogroup"] { gap: 1rem; flex-wrap: wrap; }
    [data-testid="stFileUploaderDropzone"] { border: 1px dashed #857663; border-radius: .5rem; }
    [data-testid="stBaseButton-primary"] { background: #8c412c; color: white; border: 0; }
    [data-testid="stBaseButton-primary"]:hover { background: #703321; color: white; }
    </style>
    <div class="workspace-title"><h1>Video Activity Review</h1></div>
    """,
    unsafe_allow_html=True,
)

page = st.radio(
    "Workspace",
    ["Video Analysis", "Analysis History", "Model Evaluation", "Advanced Testing"],
    horizontal=True,
    label_visibility="collapsed",
)

def submit_video(name, source, model):
    try:
        video_id = api.upload_and_analyze(name, source, model)
    except RuntimeError as error:
        st.error(str(error))
    else:
        st.session_state.pop("terminal_video", None)
        st.session_state["active_video"] = video_id
        st.session_state["analysis_notice"] = f"Analysis started for {name}. Results appear below."
        st.rerun()


if page in ("Video Analysis", "Advanced Testing", "Model Evaluation"):
    try:
        available_models = api.request("GET", "/models")
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    model_names = {
        "spatial": "Spatial autoencoder",
        "temporal": "ConvLSTM",
        "spatial_two_scene": "Spatial autoencoder (Ped1 + Ped2 experiment)",
        "motion_ped1": "Frame differencing ? UCSD Ped1",
        "motion_ped2": "Frame differencing ? UCSD Ped2",
        "motion_avenue": "Frame differencing ? Avenue pilot",
    }
    model = next((key for key in ("spatial", "spatial_two_scene", "temporal") if key in available_models), None)
    if page == "Advanced Testing":
        model = st.selectbox("Detection model", available_models, format_func=lambda key: model_names.get(key, key))
    if model is None:
        st.warning("No analysis model is available.")
    if notice := st.session_state.pop("analysis_notice", None):
        st.success(notice)

    if page == "Video Analysis":
        st.subheader("Analyze a recording")
        uploaded_file = st.file_uploader(
            "Choose an MP4, AVI, or MOV video file",
            type=["mp4", "avi", "mov"]
        )

        if uploaded_file is not None:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.write(f"**Filename**: {uploaded_file.name} ({uploaded_file.size / (1024*1024):.2f} MB)")
            with col2:
                if st.button("Analyze video", key="btn_ingest", type="primary", disabled=model is None):
                    submit_video(uploaded_file.name, uploaded_file, model)

    if page == "Model Evaluation":
        render_benchmark()
        with st.expander("Run a UCSD benchmark clip"):
            ucsd_clips = {
                f"{scene} / {os.path.basename(path)}": path
                for scene, folder in (("Ped1", "ucsd_ped1"), ("Ped2", "ucsd_ped2"))
                for path in sorted(glob.glob(f"data/raw/{folder}/test/*.mp4"))
            }
            if ucsd_clips:
                st.subheader("Analyze a UCSD benchmark clip")
                chosen_clip = st.selectbox("Choose a test clip", list(ucsd_clips))
                if st.button("Analyze UCSD clip", key="btn_ucsd_analyze", disabled=model is None):
                    path = ucsd_clips[chosen_clip]
                    with open(path, "rb") as source:
                        submit_video(os.path.basename(path), source, model)

    if page == "Advanced Testing":
        with st.expander("Run a synthetic test"):
            # Synthetic quick test clips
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
                        if st.button(f"Analyze {label}", key=f"btn_bench_{i}", disabled=model is None):
                            with open(b_path, "rb") as source:
                                submit_video(os.path.basename(b_path), source, model)

if page == "Analysis History":
    try:
        videos = api.request("GET", "/videos")
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    query = st.text_input("Search by filename").casefold()
    options = {v["id"]: v["file_name"] for v in videos if query in v["file_name"].casefold()}
    video_id = st.selectbox("Video", list(options), format_func=options.get) if options else None
    if not options:
        st.info("No matching videos.")
elif page == "Advanced Testing":
    try:
        videos = api.request("GET", "/videos")
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    options = {v["id"]: v["file_name"] for v in videos}
    video_id = st.selectbox("Video", list(options), format_func=options.get) if options else None
else:
    video_id = st.session_state.get("active_video")

@st.fragment(run_every=2 if video_id and st.session_state.get("terminal_video") != video_id else None)
def render_result(v_id, *, advanced=False):
    video_path = f"/videos/{v_id}"
    try:
        video = api.request("GET", f"{video_path}/status")
        saved_analysis = {} if video["status"] in ("queued", "processing") else api.request("GET", f"{video_path}/result", missing={})
        events = saved_analysis["events"] if saved_analysis else []
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    status = video["status"]
    timeline_rows = saved_analysis.get("timeline", [])
    threshold_used = saved_analysis.get("threshold_used")
    if status not in ("queued", "processing") and st.session_state.get("terminal_video") != v_id:
        st.session_state["terminal_video"] = v_id
        st.rerun()
    st.subheader("Analysis outcome")
    if status in ("queued", "processing"):
        st.info(f"{status.capitalize()}. This page updates automatically.")
        events = []
        timeline_rows = []
    elif status == "interrupted":
        st.warning(video["error_message"])
    elif status == "failed":
        st.error(f"Analysis failed: {video['error_message']}")
    elif not saved_analysis:
        st.info("No saved analysis is available for this video.")
    elif not events:
        st.success("No unusual activities detected by the model used for this analysis.")
    else:
        model_type = saved_analysis.get("model_type", "")
        motion = model_type.lower() in ("statisticalbaseline", "framedifference") or "motion" in model_type.lower()
        reason = (
            "Changes between sampled frames exceeded the motion threshold."
            if motion else
            "The sampled frames exceeded the model?s reconstruction-error threshold, indicating an unfamiliar visual pattern."
        )
        fraction = (
            sum(point["score"] > threshold_used for point in timeline_rows) / len(timeline_rows)
            if timeline_rows and threshold_used is not None else 0
        )
        if fraction >= 0.95:
            st.warning(
                f"Inconclusive: {fraction:.0%} of sampled frames exceeded the threshold. "
                "The model could not isolate a specific incident."
            )
        else:
            st.warning(f"{len(events)} unusual segment(s) flagged for review.")
        st.caption("Activity: Unidentified. Review the video at the listed times to identify what happened.")
        st.table([
            {
                "Start (s)": f"{event['start_sec']:.2f}",
                "End (s)": f"{event['end_sec']:.2f}",
                "Why it was flagged": reason,
            }
            for event in events
        ])

    if saved_analysis and not advanced:
        st.subheader("What happened in the video")
        observations = saved_analysis.get("activity_observations", [])
        if observations:
            st.caption("AI-assisted review of sampled frames. Times show when the frames were reviewed.")
            st.table([
                {
                    "Seen at": ", ".join(f"{time:g} s" for time in observation["times_sec"]),
                    "Activity": observation["activity"],
                    "What happened": observation["description"],
                }
                for observation in observations
            ])
        else:
            st.info("Specific actions are unidentified for this recording. The detector reports unusual visual patterns.")

    if video["media_available"]:
        st.subheader("Video Playback")
        st.video(api.media_url(f"{video_path}/media"))
    else:
        st.warning("The video file is unavailable on the API server.")

    if events and not advanced:
        fig = go.Figure()
        for number, event in enumerate(events, 1):
            fig.add_trace(go.Bar(x=[event["duration_sec"]], base=[event["start_sec"]],
                                 y=[f"Segment {number}"], orientation="h", showlegend=False))
        fig.update_layout(xaxis_title="Time (seconds)", height=min(480, 120 + 35 * len(events)))
        st.plotly_chart(fig, use_container_width=True)

    if advanced:
        with st.expander("Technical details: score timeline"):
            if saved_analysis:
                st.caption(f"Saved model: {saved_analysis['model_type']} ({saved_analysis['checkpoint_path']})")

            if timeline_rows:
                df_timeline = pd.DataFrame(timeline_rows)
                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=df_timeline["timestamp_sec"],
                    y=df_timeline["score"],
                    mode="lines+markers",
                    name="Anomaly score",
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
                        x0=evt['start_sec'],
                        x1=evt['end_sec'],
                        fillcolor="rgba(255, 0, 0, 0.2)",
                        layer="below",
                        line_width=1,
                        annotation_text=f"{evt['id']} ({evt['review_status']})",
                        annotation_position="top left"
                    )

                fig.update_layout(
                    xaxis_title="Time (seconds)",
                    yaxis_title="Anomaly score",
                    hovermode="x unified",
                    height=350,
                    margin=dict(l=40, r=40, t=20, b=40)
                )
                st.plotly_chart(fig, use_container_width=True)

    if advanced and model and video["media_available"] and video["status"] not in ("queued", "processing"):
        action = "Retry analysis" if video["status"] in ("failed", "interrupted") else "Analyze with selected model"
        if st.button(action, key=f"reanalyze_{v_id}"):
            try:
                api.analyze(v_id, model)
                st.session_state.pop("terminal_video", None)
            except RuntimeError as error:
                st.error(str(error))
            else:
                st.rerun()

    if events:
        st.subheader("Review flagged moments")
        for number, evt in enumerate(events, 1):
            with st.expander(f"Segment {number} ({evt['start_sec']:.2f} to {evt['end_sec']:.2f}s) | {evt['review_status'].replace('_', ' ').title()}"):
                if video["media_available"] and not advanced:
                    st.video(api.media_url(f"{video_path}/media"),
                             start_time=evt["start_sec"], end_time=evt["end_sec"])
                col_img, col_info, col_act = st.columns([1, 1, 1])

                with col_img:
                    st.write("**Peak Evidence Frame**")
                    if evt["evidence_frame_path"]:
                        st.image(
                            api.media_url(f"/events/{evt['id']}/evidence"),
                            caption=f"Peak at {evt['peak_timestamp_sec']:.2f}s (Frame #{evt['peak_frame_index']})",
                        )

                with col_info:
                    st.write("**Event Metrics**")
                    st.write(f"- **Start**: `{evt['start_sec']:.2f}s`")
                    st.write(f"- **End**: `{evt['end_sec']:.2f}s`")
                    st.write(f"- **Duration**: `{evt['duration_sec']:.2f}s`")
                    if advanced:
                        st.write(f"- **Peak Score**: `{evt['peak_score']:.5f}`")
                        st.write(f"- **Mean Score**: `{evt['mean_score']:.5f}`")


                with col_act:
                    st.write("**Human Review Decision**")
                    review_choice = st.radio(
                        f"Review decision for segment {number}",
                        ["unreviewed", "confirmed", "false_alert", "uncertain"],
                        index=["unreviewed", "confirmed", "false_alert", "uncertain"].index(evt['review_status']),
                        key=f"status_{evt['id']}"
                    )
                    review_note = st.text_input(
                        "Review Notes / Reason",
                        value=evt['review_note'] or "",
                        key=f"note_{evt['id']}"
                    )

                    if st.button("Save review", key=f"save_{evt['id']}"):
                        try:
                            api.review(evt["id"], review_choice, review_note)
                        except RuntimeError as error:
                            st.error(str(error))
                        else:
                            st.rerun()

        st.markdown("---")
        st.subheader("Export results")
        events_data = [
            {
                "event_id": e['id'],
                "video_id": e['video_id'],
                "start_sec": e['start_sec'],
                "end_sec": e['end_sec'],
                "duration_sec": e['duration_sec'],
                "peak_score": e['peak_score'],
                "mean_score": e['mean_score'],
                "peak_timestamp_sec": e['peak_timestamp_sec'],
                "peak_frame_index": e['peak_frame_index'],
                "review_status": e['review_status'],
                "review_note": e['review_note'],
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


if video_id:
    render_result(video_id, advanced=page == "Advanced Testing")
