from fastapi.testclient import TestClient

from local_llm_server.video_studio_server import create_video_app


def test_cold_video_app(monkeypatch, tmp_path):
    monkeypatch.delenv("KORGIS_VIDEO_STUDIO_MANAGED", raising=False)
    monkeypatch.delenv("KORGIS_VIDEO_STUDIO_PORT", raising=False)
    monkeypatch.setenv("KORGIS_VIDEO_STUDIO_DIR", str(tmp_path))
    app = create_video_app()
    with TestClient(app) as client:
        assert client.get("/health").json()["state"] == "cold"
        assert client.get("/video").status_code == 200
        assert client.get("/api/v1/video-studio/jobs").json() == {"jobs": []}
        assert client.get("/api/v1/video-studio/runtime").json()["status"] == "disabled"
        assert app.state.runtime_manager.list() == []
