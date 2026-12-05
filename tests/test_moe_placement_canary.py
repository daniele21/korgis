from __future__ import annotations

import pytest

from local_llm_server.moe_placement_canary import _overrides, _safe_host, run_canary


def test_canary_retains_all_weights_and_configures_separate_allowances(tmp_path):
    cfg = _overrides(tmp_path / "model.gguf", tmp_path / "server", "cpu", 4 * 1024**3)
    assert cfg["resource_model_weights_bytes"] == 4 * 1024**3
    assert sum(cfg[key] for key in ("resource_backend_overhead_bytes", "resource_context_cache_bytes",
                                   "resource_safety_margin_bytes")) == 2 * 1024**3
    assert cfg["llama_server_expert_placement"] == "cpu"
    assert cfg["no_download"] is True
    assert "resource_estimate_bytes" not in cfg
    with pytest.raises(ValueError):
        _overrides(tmp_path / "model.gguf", tmp_path / "server", "cpu", 6 * 1024**3)


def test_canary_fails_closed_on_pressure_or_missing_swap():
    good = {"pressure": "normal", "available_memory_source": "measured",
            "available_memory_bytes": 1000, "swap_source": "measured", "swap_used_bytes": 200}
    assert _safe_host(good, 200)
    assert not _safe_host({**good, "pressure": "elevated"})
    assert not _safe_host({**good, "swap_used_bytes": None})
    assert not _safe_host({**good, "swap_used_bytes": 257 * 1024**2}, 200)


def test_canary_missing_receipt_never_loads(monkeypatch, tmp_path):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    monkeypatch.setenv("LOCAL_LLM_ARTIFACT_VERIFICATION_DIR", str(tmp_path / "receipts"))
    report = run_canary(tmp_path / "missing.gguf", tmp_path, placement="cpu", execute=True)
    assert report["status"] == "blocked"
    assert report["reason"] == "pinned_canary_artifact_receipt_required"
    assert report["inference_exercised"] is False
    assert report["cleanup_complete"] is None
