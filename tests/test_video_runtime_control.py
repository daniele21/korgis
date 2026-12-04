import socket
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


def test_forced_start_bypasses_only_available_memory_gate(monkeypatch, tmp_path):
    from local_llm_server import video_runtime_control as module
    from local_llm_server.adaptive_memory import GIB
    from local_llm_server.resources import ResourceValue, ResourceValueSource, SystemResourceSnapshot

    def value(gib):
        return ResourceValue(gib * GIB, ResourceValueSource.MEASURED, "bytes")

    observer = Mock()
    observer.snapshot.return_value = SystemResourceSnapshot(0, "darwin", value(32), value(6))
    monkeypatch.setattr(module, "_observer_for_platform", lambda: observer)
    control = VideoRuntimeControl(8095, tmp_path, enabled=True)
    monkeypatch.setattr(control, "supported", lambda: True)
    monkeypatch.setattr(control, "port_open", lambda: False)
    monkeypatch.setattr(module, "resolve_sd_server_binary", lambda _: tmp_path / "sd-server")
    launcher = Mock(return_value=["sd-server"])
    monkeypatch.setattr(module, "launch_command", launcher)
    # No startup path should inspect tensor metadata, even if a diagnostic
    # parser would fail or take too long on a large artifact.
    from local_llm_server import video_memory
    inventory = Mock(side_effect=RuntimeError("diagnostic unavailable"))
    monkeypatch.setattr(video_memory, "describe_video_memory", inventory)
    monkeypatch.setattr(module, "describe_video_memory", inventory, raising=False)
    sock = Mock()
    sock.__enter__ = Mock(return_value=sock)
    sock.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(module.socket, "socket", lambda *args: sock)
    process = Mock()
    process.poll.return_value = None
    process.pid = 12345
    spawn = Mock(return_value=process)
    monkeypatch.setattr(module.subprocess, "Popen", spawn)
    with pytest.raises(ValueError, match="Insufficient memory"):
        control.start("automatic", None, True)
    spawn.assert_not_called()
    result = control.start("automatic", None, True, force_low_memory=True)
    assert result["owned"]
    assert result["startup_plan"]["force_low_memory"]
    assert result["startup_plan"]["backend_budget_gib"] == 8
    assert result["startup_plan"]["prefetch"] is False
    spawn.assert_called_once()
    sock.setsockopt.assert_called_once_with(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    inventory.assert_not_called()
    assert "memory_diagnostics" not in result["startup_plan"]
    control.close()


def test_shutdown_closes_real_owned_process_and_rejects_late_start(tmp_path):
    import subprocess
    import sys

    control = VideoRuntimeControl(8095, tmp_path, enabled=True)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    control.process = child
    try:
        control.shutdown()
        assert child.poll() is not None
        assert control.process is None
        with pytest.raises(ValueError, match="shutting down"):
            control.start("automatic", None, True)
        control.shutdown()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_port_preflight_allows_restart_after_server_active_close(tmp_path):
    # The server initiates TCP close, leaving its local port in TIME_WAIT.
    # This mirrors the previous trial shutting down after servicing requests.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen(4)
        control = VideoRuntimeControl(port, tmp_path, enabled=True)
        with pytest.raises(ValueError, match="active listener"):
            control.check_port_available()
        # The preceding connection probe may be queued; drain it.
        server.settimeout(2)
        probe, _ = server.accept()
        probe.close()
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            peer, _ = server.accept()
            with peer:
                peer.settimeout(2)
                peer.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b""
                client.shutdown(socket.SHUT_WR)
                assert peer.recv(1) == b""
    control.check_port_available()


def test_port_preflight_reports_reserved_port_without_signalling(monkeypatch, tmp_path):
    import errno

    control = VideoRuntimeControl(8095, tmp_path, enabled=True)
    monkeypatch.setattr(control, "port_open", lambda: False)
    sock = Mock()
    sock.__enter__ = Mock(return_value=sock)
    sock.__exit__ = Mock(return_value=False)
    sock.bind.side_effect = OSError(errno.EADDRINUSE, "Address already in use")
    monkeypatch.setattr(socket, "socket", lambda *args: sock)
    with pytest.raises(ValueError, match="8095 is still reserved"):
        control.check_port_available()
