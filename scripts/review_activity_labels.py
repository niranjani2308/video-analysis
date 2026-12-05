"""Local review of provisional activity segments."""
import hashlib
import json
from pathlib import Path

import streamlit as st

ROOT = Path("data/raw/workplace_public/ur_fall")
PROPOSALS = ROOT / "review_labels.json"
REVIEWS = ROOT / "human_reviews.json"

st.title("Review activity labels")
if not PROPOSALS.is_file():
    st.error("No provisional labels file is available.")
    st.stop()

labels = json.loads(PROPOSALS.read_text(encoding="utf-8"))["labels"]
reviews = json.loads(REVIEWS.read_text(encoding="utf-8")) if REVIEWS.is_file() else {}
options = {item["id"]: item for item in labels}
key = st.selectbox("Segment", list(options))
item = options[key]
path = Path(item["path"])
if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
    st.error("The video is unavailable or has changed since labeling.")
    st.stop()

st.write(f"Provisional activity: {item['activity']} · {item['start_sec']:.1f}–{item['end_sec']:.1f} s")
st.write(item["note"])
st.video(str(path), start_time=max(0, int(item["start_sec"]) - 1))
saved = reviews.get(key, item)
with st.form(key):
    label = st.text_input("Activity label", saved["activity"])
    start = st.number_input("Start (seconds)", min_value=0.0, value=float(saved["start_sec"]), step=0.1)
    end = st.number_input("End (seconds)", min_value=0.0, value=float(saved["end_sec"]), step=0.1)
    decision = st.selectbox("Decision", ["uncertain", "verified", "rejected"],
                            index=["uncertain", "verified", "rejected"].index(saved.get("status", "uncertain").replace("pending", "uncertain")))
    reason = st.text_area("Review note", saved.get("review_note", ""))
    if st.form_submit_button("Save review"):
        if end <= start or not label.strip():
            st.error("Enter an activity and an end time after the start.")
        else:
            reviews[key] = {**item, "activity": label.strip(), "start_sec": start,
                            "end_sec": end, "status": decision, "review_note": reason}
            scratch = REVIEWS.with_suffix(".tmp")
            scratch.write_text(json.dumps(reviews, indent=2), encoding="utf-8")
            scratch.replace(REVIEWS)
            st.success("Review saved separately from the original proposal.")
