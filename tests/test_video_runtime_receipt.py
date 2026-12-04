import os

import pytest

from local_llm_server import video_runtime_receipt as module


def test_receipt_requires_same_process_identity_and_orphan_parent(monkeypatch, tmp_path):
    receipt = module.RuntimeReceipt(tmp_path / "owner.json", 8095)
    identity = {"pid": 1234, "uid": os.getuid(), "ppid": os.getpid(),
                "started": "Fri Dec 4 09:00:00 2026", "command": "/bin/sd-server --listen-port 8095"}
    monkeypatch.setattr(module, "process_identity", lambda pid: identity.copy())
    monkeypatch.setattr(module, "listener_pids", lambda port: {1234})
    assert receipt.record(1234)
    assert receipt.orphan_pid() is None
    identity["ppid"] = 1
    assert receipt.orphan_pid() == 1234
    identity["started"] = "Fri Dec 4 10:00:00 2026"
    assert receipt.orphan_pid() is None
    with pytest.raises(ValueError, match="identity"):
        receipt.stop_orphan(1234)
    identity["started"] = "Fri Dec 4 09:00:00 2026"
    monkeypatch.setattr(module, "listener_pids", lambda port: {1234, 5678})
    assert receipt.orphan_pid() is None


def test_unrecorded_listener_is_never_signalled(monkeypatch, tmp_path):
    receipt = module.RuntimeReceipt(tmp_path / "owner.json", 8095)
    def unexpected(*args):
        raise AssertionError("unverified process must not be signalled")
    monkeypatch.setattr(module.os, "kill", unexpected)
    with pytest.raises(ValueError, match="identity"):
        receipt.stop_orphan(1234)


def test_verified_orphan_sigterm_only(monkeypatch, tmp_path):
    receipt = module.RuntimeReceipt(tmp_path / "owner.json", 8095)
    identity = {"pid": 1234, "uid": os.getuid(), "ppid": os.getpid(),
                "started": "start", "command": "/bin/sd-server"}
    monkeypatch.setattr(module, "process_identity", lambda pid: identity.copy() if identity else None)
    monkeypatch.setattr(module, "listener_pids", lambda port: {1234})
    assert receipt.record(1234)
    identity["ppid"] = 1
    sent = []
    def stop(pid, sig):
        sent.append((pid, sig))
        identity.clear()
    monkeypatch.setattr(module.os, "kill", stop)
    receipt.stop_orphan(1234)
    assert sent == [(1234, module.signal.SIGTERM)]
    assert not receipt.path.exists()
