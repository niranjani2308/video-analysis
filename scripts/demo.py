"""Generate a synthetic demo or verify the upload-to-review workflow."""
import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from backend.src.engine.datasets.synthetic_generator import create_synthetic_video
from backend.src.engine.evaluation.metrics import count_event_matches


DEMO_PATH = Path("data/raw/benchmark_test/demo_motion.mp4")
PROFILE = "motion_ped2"


def make_clip(path):
    return create_synthetic_video(
        str(path), duration_sec=5.0, fps=10, anomaly_window=(1.4, 3.4),
    )


def verify():
    from fastapi.testclient import TestClient
    from frontend.src.api_client import VideoAPI

    root = Path.cwd()
    with TemporaryDirectory(prefix="video-analysis-demo-") as folder:
        scratch = Path(folder)
        (scratch / "configs").mkdir()
        shutil.copy2(root / "configs/motion_alerts.json", scratch / "configs/motion_alerts.json")
        previous_db = os.environ.get("VIDEO_DB_PATH")
        os.environ["VIDEO_DB_PATH"] = str(scratch / "demo.db")
        os.chdir(scratch)
        try:
            from backend.src.api.db import engine
            from backend.src.api.main import app

            path, ground_truth = make_clip(scratch / "source.mp4")
            with TestClient(app) as client, Path(path).open("rb") as video:
                api = VideoAPI(client)
                video_id = api.upload_and_analyze(Path(path).name, video, PROFILE)
                assert api.request("GET", f"/videos/{video_id}/status")["status"] == "completed"
                result = api.request("GET", f"/videos/{video_id}/result")
                assert result["timeline"]
                windows = [(label["start_sec"], label["end_sec"]) for label in ground_truth]
                events = result["events"]
                assert count_event_matches([(event["start_sec"], event["end_sec"]) for event in events], windows)
                event = next(event for event in events if any(
                    event["start_sec"] <= end and start <= event["end_sec"] for start, end in windows
                ))
                event_id = event["id"]
                assert client.get(f"/events/{event_id}/evidence").headers["content-type"] == "image/jpeg"
                api.review(event_id, "confirmed", "Synthetic demo review")

            with TestClient(app) as restarted:
                result = VideoAPI(restarted).request("GET", f"/videos/{video_id}/result")
                saved_event = next(event for event in result["events"] if event["id"] == event_id)
                assert saved_event["review_status"] == "confirmed"
                assert saved_event["review_note"] == "Synthetic demo review"
            print(f"Demo verified: {len(result['timeline'])} scores, {len(result['events'])} events, review survived restart.")
        finally:
            if "engine" in locals():
                engine.dispose()
            os.chdir(root)
            if previous_db is None:
                os.environ.pop("VIDEO_DB_PATH", None)
            else:
                os.environ["VIDEO_DB_PATH"] = previous_db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the complete API flow in temporary storage")
    if parser.parse_args().verify:
        verify()
    else:
        path, _ = make_clip(DEMO_PATH)
        print(f"Demo clip: {Path(path).resolve()}")
        print("Select the UCSD Ped2 frame-difference profile and upload this clip in the dashboard.")


if __name__ == "__main__":
    main()
