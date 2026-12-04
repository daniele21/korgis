"""Preflight never starts an inference engine or leaks local paths."""
from __future__ import annotations

import hashlib
import json

import pytest

from local_llm_server.moe_stream_preflight import PilotBudget, preflight
from local_llm_server.resources import ResourceBudget
from local_llm_server.resources import (
    ResourceValue,
    ResourceValueSource,
    SystemResourceSnapshot,
)


def _measured(value):
    return ResourceValue(value, ResourceValueSource.MEASURED, "bytes")


def _snapshot(available=14 * 1024**3):
    return SystemResourceSnapshot(
        captured_at_monotonic=1.0,
        platform="darwin",
        total_memory_bytes=_measured(32 * 1024**3),
        available_memory_bytes=_measured(available),
        swap_used_bytes=_measured(512 * 1024**2),
    )


def _binary(tmp_path):
    path = tmp_path / "private-backend-executable"
    path.write_bytes(b"fake-executable")
    path.chmod(0o755)
    return path


def _runner(_binary, option):
    if option == "--version":
        return "version: 10621 (c1d0e7a)"
    if option == "--help":
        return "--moe-stream-cache --moe-stream-io-threads"
    raise AssertionError("unexpected execution")


def test_ready_for_pilot_only_with_verified_binary_and_headroom(tmp_path):
    binary = _binary(tmp_path)
    report = preflight(
        binary, run_option=_runner, snapshot=_snapshot(),
        system="Darwin", architecture="arm64",
    )
    assert report["status"] == "ready_for_bounded_pilot"
    assert report["inference_exercised"] is False
    assert report["device_memory_safety_claim"] is False
    assert report["model_fit_claim"] is False
    assert report["host"]["os_reserve_bytes"] == 6 * 1024**3
    assert str(tmp_path) not in json.dumps(report)
    assert report["binary_sha256"] is not None


def test_default_unsupported_platform_fails_before_binary_probe(tmp_path):
    binary = _binary(tmp_path)
    def fail(*_args):
        raise AssertionError("must not execute backend")
    report = preflight(binary, run_option=fail, system="Linux", architecture="x86_64")
    assert report["reason"] == "unsupported_platform"


def test_selected_binary_missing_fails_closed(tmp_path):
    report = preflight(
        tmp_path / "missing", system="Darwin", architecture="arm64",
    )
    assert report["reason"] == "selected_binary_unavailable"
    assert str(tmp_path) not in json.dumps(report)


def test_unadvertised_flags_fail_closed(tmp_path):
    report = preflight(
        _binary(tmp_path), run_option=lambda b, o: (
            "version: 10621 (c1d0e7a)" if o == "--version" else "--moe-stream-cache"
        ), system="Darwin", architecture="arm64",
    )
    assert report["reason"] == "moe_stream_flags_unavailable"


@pytest.mark.parametrize("available", [None, 0, 3 * 1024**3, 5 * 1024**3])
def test_missing_or_low_host_headroom_cannot_pass(tmp_path, available):
    resource = (
        ResourceValue.unavailable("bytes") if available is None
        else _measured(available)
    )
    snapshot = SystemResourceSnapshot(
        captured_at_monotonic=1, platform="darwin",
        total_memory_bytes=_measured(32 * 1024**3),
        available_memory_bytes=resource,
    )
    report = preflight(
        _binary(tmp_path), run_option=_runner, snapshot=snapshot,
        system="Darwin", architecture="arm64",
    )
    assert report["status"] == "blocked"
    assert report["reason"] in {"host_headroom_insufficient", "host_memory_unavailable"}


def test_binary_probe_timeout_is_not_success(tmp_path):
    def fail(_binary, _option):
        import subprocess
        raise subprocess.TimeoutExpired("llama-server", 10)
    report = preflight(
        _binary(tmp_path), run_option=fail,
        system="Darwin", architecture="arm64",
    )
    assert report["reason"] == "binary_probe_failed"


def test_model_artifact_is_verified_without_loading(tmp_path):
    binary = _binary(tmp_path)
    model = tmp_path / "private-model.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 32)
    report = preflight(
        binary, model_path=model, run_option=_runner,
        snapshot=_snapshot(), system="Darwin", architecture="arm64",
    )
    assert report["model_artifact"]["disk_bytes"] == 36
    assert len(report["model_artifact"]["sha256"]) == 64
    assert str(model) not in json.dumps(report)
    assert report["inference_exercised"] is False


def _pilot(tmp_path, *, available=26 * 1024**3, cache_gib=2, resource_budget=None):
    binary = _binary(tmp_path)
    model = tmp_path / "private-model.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 32)
    return preflight(
        binary, model_path=model,
        expected_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        expected_model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        pilot_budget=PilotBudget(cache_gib, 1024**3, 1024**3, 1024**3),
        resource_budget=resource_budget,
        run_option=_runner, snapshot=_snapshot(available),
        system="Darwin", architecture="arm64",
    )


def test_pilot_checks_exact_identity_and_canonical_full_weights_plus_cache(tmp_path):
    report = _pilot(tmp_path)
    assert report["status"] == "ready_for_bounded_pilot"
    assert report["binary_digest_matches"] is True
    assert report["model_digest_matches"] is True
    admission = report["pilot_admission"]
    assert admission["decision"] == "admit"
    assert admission["resident_discount_applied"] is False
    assert admission["estimate_bytes"] == 36 + 5 * 1024**3
    assert admission["envelope"]["complete"] is True
    assert report["load_authorized"] is False
    assert str(tmp_path) not in json.dumps(report)


def test_pilot_fails_canonical_growth_even_when_basic_headroom_passes(tmp_path):
    report = _pilot(tmp_path, available=10 * 1024**3)
    assert report["status"] == "blocked"
    assert report["reason"] == "pilot_admission_not_confirmed"
    assert report["pilot_admission"]["decision"] == "reject"
    assert report["load_authorized"] is False


def test_pilot_fails_configured_budget(tmp_path):
    report = _pilot(tmp_path, resource_budget=ResourceBudget(4 * 1024**3))
    assert report["pilot_admission"]["decision"] == "reject"
    assert report["status"] == "blocked"


def test_pilot_requires_both_pinned_identities(tmp_path):
    report = preflight(
        _binary(tmp_path), pilot_budget=PilotBudget(1, 1, 1, 1),
        run_option=_runner, snapshot=_snapshot(),
        system="Darwin", architecture="arm64",
    )
    assert report["reason"] == "pilot_identity_required"


def test_binary_digest_mismatch_never_executes(tmp_path):
    def fail(*_args):
        raise AssertionError("unmatched binary must not execute")
    report = preflight(
        _binary(tmp_path), expected_binary_sha256="0" * 64,
        run_option=fail, system="Darwin", architecture="arm64",
    )
    assert report["reason"] == "binary_digest_mismatch"
    assert report["binary_digest_matches"] is False


def test_model_digest_mismatch_blocks_pilot(tmp_path):
    model = tmp_path / "private-model.gguf"
    model.write_bytes(b"GGUF")
    report = preflight(
        _binary(tmp_path), model_path=model, expected_model_sha256="0" * 64,
        run_option=_runner, snapshot=_snapshot(),
        system="Darwin", architecture="arm64",
    )
    assert report["reason"] == "model_digest_mismatch"
    assert report["model_digest_matches"] is False


@pytest.mark.parametrize("values", [(0, 1, 1, 1), (1, -1, 1, 1), (True, 1, 1, 1)])
def test_pilot_budget_requires_positive_integer_components(values):
    with pytest.raises(ValueError):
        PilotBudget(*values)


def test_preflight_accepts_explicit_pinned_shallow_build_with_native_flags(tmp_path):
    def runner(_binary, option):
        if option == "--version":
            return "version: 1 (1248fd8)"
        return "--moe-stream-cache --moe-stream-io-threads --mmap --no-mmap --no-direct-io"

    report = preflight(
        _binary(tmp_path), run_option=runner, snapshot=_snapshot(),
        system="Darwin", architecture="arm64",
    )
    assert report["status"] == "ready_for_bounded_pilot"
    assert report["backend_compatibility_profile"] == "experimental-moe-stream-pilot"
    assert report["load_authorized"] is False
