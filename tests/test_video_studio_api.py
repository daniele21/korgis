from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_llm_server.video_studio_api import (
    VideoRequest, native_payload, install_video_studio_api, NativeVideo,
)


def test_distilled_payload_and_frame_alignment():
    data = native_payload(VideoRequest(prompt="a cat"))
    assert data["sample_params"]["sample_steps"] == 8
    assert len(data["sample_params"]["custom_sigmas"]) == 9
    assert data["sample_params"]["guidance"]["txt_cfg"] == 1
    assert data["vae_tiling_params"]["temporal_tiling"] is True
    with pytest.raises(ValueError, match="8n"):
        native_payload(VideoRequest(prompt="cat", video_frames=32))
    with pytest.raises(ValueError, match="pixel-frame"):
        native_payload(VideoRequest(prompt="cat", width=768, height=768, video_frames=121))


def test_disabled_native_runtime(monkeypatch, tmp_path):
    monkeypatch.delenv("KORGIS_VIDEO_STUDIO_PORT", raising=False)
    monkeypatch.setenv("KORGIS_VIDEO_STUDIO_DIR", str(tmp_path))
    app = install_video_studio_api(FastAPI())
    client = TestClient(app)
    assert client.get("/api/v1/video-studio/capabilities").json()["ready"] is False
    assert client.post("/api/v1/video-studio/jobs", json={"prompt": "cat"}).status_code == 503
    assert client.get("/api/v1/video-studio/jobs").json() == {"jobs": []}


def test_native_lifecycle_and_saved_artifact(monkeypatch, tmp_path):
    import base64

    monkeypatch.setenv("KORGIS_VIDEO_STUDIO_PORT", "8095")
    monkeypatch.setenv("KORGIS_VIDEO_STUDIO_DIR", str(tmp_path))
    video = b"\x1a\x45\xdf\xa3" + b"test"
    def call(self, path, payload=None):
        if path.endswith("capabilities"):
            return {"supported_modes": ["vid_gen"], "output_formats_by_mode": {"vid_gen": ["webm"]}}
        if path.endswith("vid_gen"):
            return {"id": "job_test", "status": "queued"}
        if path.endswith("/cancel"):
            return {"cancel_requested": True}
        return {"status": "completed", "started": 1000, "completed": 2000,
                "result": {"output_format": "webm", "b64_json": base64.b64encode(video).decode(),
                           "fps": 24, "frame_count": 33, "mime_type": "video/webm"}}
    monkeypatch.setattr(NativeVideo, "call", call)
    app = install_video_studio_api(FastAPI())
    client = TestClient(app)
    assert client.get("/api/v1/video-studio/capabilities").json()["ready"]
    response = client.post("/api/v1/video-studio/jobs", json={"prompt": "cat"})
    assert response.status_code == 202
    job_id = response.json()["id"]
    assert client.post(f"/api/v1/video-studio/jobs/{job_id}/cancel").json()["cancel_requested"]
    assert client.get(f"/api/v1/video-studio/jobs/{job_id}").json()["status"] == "completed"
    assert client.get(f"/api/v1/video-studio/jobs/{job_id}/content").content == video
    second = TestClient(install_video_studio_api(FastAPI()))
    assert second.get("/api/v1/video-studio/jobs").json()["jobs"][0]["id"] == job_id
    assert second.get(f"/api/v1/video-studio/jobs/{job_id}/content").content == video


def test_assets_are_in_canonical_studio():
    root = Path(__file__).parents[1] / "src/local_llm_server"
    assert '"/video"' in (root / "studio_ui.py").read_text()
    assert "video-studio.js" in (root / "static/config.js").read_text()
