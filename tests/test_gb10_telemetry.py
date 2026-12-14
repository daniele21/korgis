from __future__ import annotations

import subprocess

from local_llm_server import gb10_telemetry


def test_gb10_telemetry_preserves_unavailable_and_zero(monkeypatch):
    monkeypatch.setattr(gb10_telemetry.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gb10_telemetry.platform, "machine", lambda: "aarch64")
    sample = gb10_telemetry.sample_gb10(
        runner=lambda _: "NVIDIA GB10, 0, N/A, 48, 23.5, 800, [Not Supported]"
    )
    assert sample["device"] == "nvidia-gb10"
    metrics = sample["metrics"]
    assert metrics["gpu_utilization_pct"]["value"] == 0
    assert metrics["gpu_utilization_pct"]["source"] == "measured"
    assert metrics["memory_controller_utilization_pct"]["value"] is None
    assert metrics["reported_power_w"]["value"] == 23.5
    assert metrics["memory_clock_mhz"]["source"] == "unavailable"
    assert "accelerator_memory_bytes" not in metrics


def test_gb10_telemetry_rejects_invalid_values_and_other_gpu(monkeypatch):
    monkeypatch.setattr(gb10_telemetry.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gb10_telemetry.platform, "machine", lambda: "aarch64")
    sample = gb10_telemetry.sample_gb10(
        runner=lambda _: "NVIDIA GB10, 101, -1, nan, inf, -9, 0"
    )
    assert sample["metrics"]["gpu_utilization_pct"]["value"] is None
    assert sample["metrics"]["reported_power_w"]["value"] is None
    assert sample["metrics"]["memory_clock_mhz"]["value"] == 0
    sample = gb10_telemetry.sample_gb10(runner=lambda _: "NVIDIA A100, 1, 2, 3, 4, 5, 6")
    assert sample["device"] is None
    assert all(v["value"] is None for v in sample["metrics"].values())


def test_gb10_telemetry_failure_and_non_linux(monkeypatch):
    monkeypatch.setattr(gb10_telemetry.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gb10_telemetry.platform, "machine", lambda: "aarch64")

    def fail(_):
        raise subprocess.TimeoutExpired("nvidia-smi", 2)

    assert gb10_telemetry.sample_gb10(runner=fail)["device"] is None
    monkeypatch.setattr(gb10_telemetry.platform, "system", lambda: "Darwin")

    def unexpected(_):
        raise AssertionError("should not run command")

    assert gb10_telemetry.sample_gb10(runner=unexpected)["device"] is None
