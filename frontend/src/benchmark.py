"""Show recorded frame and event results by scoring method."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st


RESULT_FILES = (
    Path("experiments/results/evaluation_report.json"),
    Path("experiments/results/ucsd_event_evaluation_verified.json"),
    Path("experiments/results/ucsd_event_evaluation.json"),
)
MODELS = {
    "StatisticalBaseline": "Frame differencing",
    "ConvAutoencoder": "Spatial autoencoder",
    "ConvLSTM": "ConvLSTM",
}


def benchmark_rows(report):
    """Build one row per model, including event metrics when available."""
    rows = []
    for key, label in MODELS.items():
        metrics = report.get(key)
        if not isinstance(metrics, dict):
            continue
        events = metrics.get("event_metrics", {})
        matched = events.get("matched")
        rows.append({
            "Method": label,
            "Frame ROC AUC": metrics.get("roc_auc"),
            "Frame F1": metrics.get("f1_score"),
            "Events detected": f"{matched} / {events['annotated_events']}" if matched is not None else None,
            "False alerts": events.get("false_events"),
            "False alerts/hour": events.get("false_events_per_hour"),
        })
    return rows


def render_benchmark():
    st.subheader("Benchmark Results")
    reports = [path for path in RESULT_FILES if path.is_file()]
    if not reports:
        st.info("Run the UCSD Ped2 evaluation to generate a benchmark report.")
        return

    # Prefer the most recent recorded run and let the reviewer open older reports.
    reports.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    path = st.selectbox("Saved report", reports, format_func=lambda item: item.name)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        st.error(f"Could not read the benchmark report: {error}")
        return

    rows = benchmark_rows(report)
    if not rows:
        st.warning("No recognized scoring results in this report.")
        return

    st.caption(f"{report.get('dataset', 'Unknown dataset')} · {report.get('total_test_videos', '?')} test clips")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if all(row["Events detected"] is None for row in rows):
        st.info("This report contains frame metrics. Run the current evaluation to record event metrics.")
    else:
        st.caption("An event is detected when a candidate overlaps a labeled interval. Each interval is matched at most once.")
