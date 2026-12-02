from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_llm_server.video_runtime_control import VideoRuntimeControl
from local_llm_server.video_studio_api import install_video_studio_api


def test_external_runtime_is_not_owned(monkeypatch, tmp_path):
    control = VideoRuntimeControl(8095, tmp_path, enabled=True)
    monkeypatch.setattr(control, "supported", lambda: True)
    monkeypatch.setattr(control, "port_open", lambda: True)
    assert control.snapshot()["status"] == "external"
    with pytest.raises(ValueError, match="external"):
        control.start("automatic", None, True)
    control.close()
    assert control.snapshot()["status"] == "external"


def test_owned_process_is_terminated(tmp_path):
    control = VideoRuntimeControl(8095, tmp_path, enabled=True)
    process = Mock()
    process.poll.return_value = None
    control.process = process
    control.close()
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=10)
    assert control.process is None


def test_runtime_mutation_requires_loopback(monkeypatch, tmp_path):
    monkeypatch.setenv("KORGIS_VIDEO_STUDIO_MANAGED", "1")
    monkeypatch.setenv("KORGIS_VIDEO_STUDIO_DIR", str(tmp_path))
    app = install_video_studio_api(FastAPI())
    client = TestClient(app)
    assert client.post("/api/v1/video-studio/runtime/start", json={}).status_code == 403
    assert client.post("/api/v1/video-studio/runtime/stop", json={}).status_code == 403
