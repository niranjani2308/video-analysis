"""HTTP client for the dashboard's video and review operations."""
import os
from pathlib import Path

import httpx
from dotenv import dotenv_values


class VideoAPI:
    def __init__(self, client=None):
        self.client = client
        settings = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
        self.base_url = (os.getenv("VIDEO_API_URL") or settings.get("VIDEO_API_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.public_url = (os.getenv("VIDEO_MEDIA_URL") or settings.get("VIDEO_MEDIA_URL") or self.base_url).rstrip("/")

    def media_url(self, path):
        return f"{self.public_url}{path}"

    def request(self, method, path, *, missing=None, **kwargs):
        try:
            if self.client is not None:
                response = self.client.request(method, path, **kwargs)
            else:
                response = httpx.request(method, f"{self.base_url}{path}", timeout=60, **kwargs)
        except httpx.RequestError as error:
            raise RuntimeError("Could not connect to FastAPI. Check VIDEO_API_URL and start the API.") from error
        if response.status_code == 404 and missing is not None:
            return missing
        if response.is_error:
            try:
                detail = response.json().get("detail", response.reason_phrase)
            except ValueError:
                detail = response.reason_phrase
            raise RuntimeError(f"API error {response.status_code}: {detail}")
        return response.json()

    def upload_and_analyze(self, name, source, model):
        video = self.request("POST", "/videos", files={"file": (name, source)})
        self.analyze(video["video_id"], model)
        return video["video_id"]

    def analyze(self, video_id, model):
        return self.request("POST", f"/videos/{video_id}/analyze", json={"model": model})

    def review(self, event_id, status, note):
        return self.request(
            "PATCH", f"/events/{event_id}/review",
            json={"review_status": status, "review_note": note},
        )
