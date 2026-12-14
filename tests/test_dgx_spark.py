from __future__ import annotations

import subprocess

from local_llm_server import dgx_spark, resources, resource_policy
from local_llm_server.resource_manager import AdmissionDecision
from local_llm_server.resource_policy import ResourcePolicySettings, build_resource_manager


def linux_arm(monkeypatch):
    monkeypatch.setattr(dgx_spark.platform, "system", lambda: "Linux")
    monkeypatch.setattr(dgx_spark.platform, "machine", lambda: "aarch64")


def test_gb10_probe_is_allowlisted(monkeypatch):
    linux_arm(monkeypatch)
    assert dgx_spark.probe_gb10(runner=lambda _: "NVIDIA GB10, 580.95.05") == {
        "accelerator": "nvidia-gb10", "driver_version": "580.95.05",
        "memory_architecture": "unified",
    }
    for raw in ("NVIDIA A100, 580.95.05", "NVIDIA GB10, private/path",
                "NVIDIA GB10, 580.95.05\nNVIDIA GB10, 580.95.05"):
        assert dgx_spark.probe_gb10(runner=lambda _: raw) is None


def test_probe_failure_is_unavailable(monkeypatch):
    linux_arm(monkeypatch)

    def fail(_):
        raise subprocess.TimeoutExpired("nvidia-smi", 15)

    assert dgx_spark.probe_gb10(runner=fail) is None


def test_preflight_requires_cuda_and_never_authorizes_load(monkeypatch, tmp_path):
    linux_arm(monkeypatch)
    monkeypatch.setattr(resources, "_read_linux_meminfo", lambda _: {
        "MemTotal": 128 * 1024**2, "MemAvailable": 110 * 1024**2,
        "SwapTotal": 1024, "SwapFree": 512,
    })
    binary = tmp_path / "llama-server"
    binary.touch()

    def run(args):
        return "NVIDIA GB10, 580.95.05" if args[0] == "nvidia-smi" else "  CUDA0: NVIDIA GB10 (121)"

    report = dgx_spark.preflight(binary, runner=run)
    assert report["preflight_passed"] is True
    assert report["load_authorized"] is False
    assert report["representative_inference_validated"] is False
    assert report["swap_used_bytes"] == 512 * 1024
    assert str(tmp_path) not in str(report)
    assert dgx_spark.preflight(binary, runner=lambda _: "NVIDIA GB10, 580.95.05")["preflight_passed"] is False


def test_linux_guard_opt_in_and_refusal(monkeypatch):
    monkeypatch.setattr(resource_policy.platform, "system", lambda: "Linux")
    monkeypatch.setattr(resources, "_read_linux_meminfo", lambda _: {
        "MemTotal": 128 * 1024**2, "MemAvailable": 100 * 1024**2,
    })
    assert build_resource_manager(ResourcePolicySettings()) is None
    manager = build_resource_manager(ResourcePolicySettings(host_memory_guard_enabled=True))
    assert manager.host_protection_enabled
    assert manager.preview_reservation(4 * 1024**3).decision is AdmissionDecision.ADMIT
    assert manager.preview_reservation(100 * 1024**3).decision is AdmissionDecision.REJECT
    monkeypatch.setattr(resources, "_read_linux_meminfo", lambda _: {})
    assert manager.preview_reservation(1).decision is AdmissionDecision.REJECT


def test_invalid_linux_memory_is_unavailable(monkeypatch):
    linux_arm(monkeypatch)
    monkeypatch.setattr(resources, "_read_linux_meminfo", lambda _: {
        "MemTotal": 100, "MemAvailable": 101, "SwapTotal": 10, "SwapFree": 11,
    })
    snapshot = resources.StandardLibraryResourceObserver().snapshot()
    assert snapshot.available_memory_bytes.value is None
    assert snapshot.swap_used_bytes.value is None
    assert snapshot.accelerator_memory_bytes.value is None


def test_opt_in_runtime_identity_uses_observed_gb10(monkeypatch):
    from local_llm_server.runtime_identity import local_hardware_profile

    linux_arm(monkeypatch)
    monkeypatch.setenv("LOCAL_LLM_DGX_SPARK", "1")
    monkeypatch.setattr(dgx_spark, "probe_gb10", lambda: {
        "accelerator": "nvidia-gb10", "driver_version": "580.95.05",
        "memory_architecture": "unified",
    })
    monkeypatch.setattr(resources, "_read_linux_meminfo", lambda _: {
        "MemTotal": 128 * 1024**2, "MemAvailable": 100 * 1024**2,
    })
    hardware = local_hardware_profile()
    assert hardware.accelerator == "nvidia-gb10"
    assert hardware.total_memory_bytes == 128 * 1024**3
    assert hardware.extra["memory_architecture"] == "unified"
    monkeypatch.setattr(dgx_spark, "probe_gb10", lambda: None)
    assert local_hardware_profile().accelerator is None
