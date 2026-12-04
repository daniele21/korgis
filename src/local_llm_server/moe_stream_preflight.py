"""Read-only macOS preflight for experimental llama.cpp MoE SSD streaming.

This only verifies the selected executable's advertised options and observed
host headroom. It never loads a model, makes network requests or edits runtime
configuration. A PASS is not model-fit, throughput or safety evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Callable

from .artifact_identity import sha256_file
from .memory_envelope import resident_memory_envelope
from .resource_manager import AdmissionDecision, ResourceManager
from .resource_policy import ResourcePolicySettings
from .runtime_admission import admission_metadata
from .llama_server_compat import (
    advertises_cli_option,
    validate_llama_server_binary,
)
from .resources import ResourceBudget, ResourcePressure, SystemResourceSnapshot, classify_memory_pressure
from .resources_macos import MacOSResourceObserver

_GIB = 1024**3
_FLAGS = ("--moe-stream-cache", "--moe-stream-io-threads")
CommandRunner = Callable[[Path, str], str]


def _run_option(binary: Path, option: str) -> str:
    result = subprocess.run(
        [str(binary), option],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("selected backend option probe failed")
    return result.stdout + "\n" + result.stderr


@dataclass(frozen=True, slots=True)
class PilotBudget:
    """Configured inputs for a single-runtime conservative diagnostic."""

    cache_gib: int
    backend_overhead_bytes: int
    context_cache_bytes: int
    safety_margin_bytes: int

    def __post_init__(self) -> None:
        for value in (self.cache_gib, self.backend_overhead_bytes,
                      self.context_cache_bytes, self.safety_margin_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("pilot budgets must be positive integers")

    def envelope(self, artifact_bytes: int):
        # No resident discount: match the existing serving envelope, using
        # exact on-disk bytes for this explicitly selected single-file model.
        return resident_memory_envelope({
            "resource_model_weights_bytes": artifact_bytes,
            "llama_server_moe_stream_cache_gib": self.cache_gib,
            "resource_backend_overhead_bytes": self.backend_overhead_bytes,
            "resource_context_cache_bytes": self.context_cache_bytes,
            "resource_safety_margin_bytes": self.safety_margin_bytes,
        })


@dataclass(frozen=True, slots=True)
class _FrozenObserver:
    observation: SystemResourceSnapshot

    def snapshot(self) -> SystemResourceSnapshot:
        return self.observation


def _valid_digest(value: str | None) -> bool:
    return value is not None and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def preflight(
    binary: Path,
    *,
    model_path: Path | None = None,
    expected_binary_sha256: str | None = None,
    expected_model_sha256: str | None = None,
    pilot_budget: PilotBudget | None = None,
    resource_budget: ResourceBudget | None = None,
    run_option: CommandRunner = _run_option,
    snapshot: SystemResourceSnapshot | None = None,
    system: str | None = None,
    architecture: str | None = None,
) -> dict[str, object]:
    """Return a bounded, path-free preflight report; never start inference."""
    host_system = (system or platform.system()).lower()
    host_arch = (architecture or platform.machine()).lower()
    report: dict[str, object] = {
        "schema": "korgis-moe-stream-mac-preflight-v1",
        "status": "blocked",
        "reason": "not_checked",
        "platform": host_system,
        "architecture": host_arch,
        "experimental_backend": True,
        "inference_exercised": False,
        "device_memory_safety_claim": False,
        "model_fit_claim": False,
        "binary_sha256": None,
        "binary_build": None,
        "binary_commit": None,
        "flags": {name: False for name in _FLAGS},
        "model_artifact": None,
        "binary_digest_matches": None,
        "model_digest_matches": None,
        "pilot_admission": None,
        "load_authorized": False,
        "host": {
            "total_memory_bytes": None,
            "available_memory_bytes": None,
            "swap_used_bytes": None,
            "derived_pressure": "unknown",
            "os_reserve_bytes": None,
        },
    }

    def blocked(reason: str) -> dict[str, object]:
        report["reason"] = reason
        return report

    if (
        (expected_binary_sha256 is not None and not _valid_digest(expected_binary_sha256))
        or (expected_model_sha256 is not None and not _valid_digest(expected_model_sha256))
    ):
        return blocked("expected_digest_invalid")
    if expected_model_sha256 is not None and model_path is None:
        return blocked("model_artifact_unavailable")
    if pilot_budget is not None and (
        model_path is None or expected_binary_sha256 is None or expected_model_sha256 is None
    ):
        return blocked("pilot_identity_required")

    if host_system != "darwin" or host_arch != "arm64":
        return blocked("unsupported_platform")
    if not binary.is_file():
        return blocked("selected_binary_unavailable")
    if not os.access(binary, os.X_OK):
        return blocked("selected_binary_not_executable")

    try:
        report["binary_sha256"] = sha256_file(binary)
        if expected_binary_sha256 is not None:
            report["binary_digest_matches"] = report["binary_sha256"] == expected_binary_sha256
            if not report["binary_digest_matches"]:
                return blocked("binary_digest_mismatch")
        version_text = run_option(binary, "--version")
        options = run_option(binary, "--help")
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
        return blocked("binary_probe_failed")

    try:
        compatibility = validate_llama_server_binary(
            binary, allow_experimental_moe=True, run_command=lambda _: version_text,
        )
    except (RuntimeError, ValueError):
        return blocked("binary_identity_unattributable_or_unsupported")
    version = compatibility.identity
    if version is None or not compatibility.modern_runtime_options:
        return blocked("binary_identity_unattributable_or_unsupported")
    report["binary_build"] = version.build
    report["binary_commit"] = version.commit
    report["backend_compatibility_profile"] = compatibility.profile
    required_flags = (*_FLAGS, "--mmap", "--no-mmap", "--no-direct-io") if compatibility.exact_moe_stream_pilot else _FLAGS
    report["flags"] = {name: advertises_cli_option(options, name) for name in required_flags}
    if not all(report["flags"].values()):
        return blocked("moe_stream_flags_unavailable")

    if model_path is not None:
        from .gguf_artifacts import is_numbered_gguf

        if is_numbered_gguf(model_path):
            return blocked("split_gguf_unsupported_for_experimental_pilot")
        if not model_path.is_file():
            return blocked("model_artifact_unavailable")
        try:
            # Verify an optional model artifact by streaming reads, never mmap
            # or loading backend weights. Size does not imply resident RAM.
            report["model_artifact"] = {
                "sha256": sha256_file(model_path),
                "disk_bytes": model_path.stat().st_size,
            }
            if expected_model_sha256 is not None:
                report["model_digest_matches"] = (
                    report["model_artifact"]["sha256"] == expected_model_sha256
                )
                if not report["model_digest_matches"]:
                    return blocked("model_digest_mismatch")
        except OSError:
            return blocked("model_artifact_verification_failed")

    try:
        measurement = snapshot or MacOSResourceObserver().snapshot()
        total = measurement.total_memory_bytes.value
        available = measurement.available_memory_bytes.value
        swap = measurement.swap_used_bytes.value
        pressure = classify_memory_pressure(measurement)
    except (OSError, ValueError, subprocess.SubprocessError):
        return blocked("host_observation_failed")

    host = report["host"]
    host["total_memory_bytes"] = total
    host["available_memory_bytes"] = available
    host["swap_used_bytes"] = swap
    host["derived_pressure"] = pressure.value
    if not isinstance(total, int) or not isinstance(available, int) or total <= 0:
        return blocked("host_memory_unavailable")
    # Mirrors the conservative 18.75% / 2-6 GiB operational OS reserve
    # for *preflight only*. Runtime admission remains the authority.
    reserve = max(2 * _GIB, min(6 * _GIB, ceil(total * 0.1875)))
    host["os_reserve_bytes"] = reserve
    if pressure is not ResourcePressure.NORMAL or available <= reserve:
        return blocked("host_headroom_insufficient")

    if pilot_budget is not None:
        artifact_bytes = report["model_artifact"]["disk_bytes"]
        if artifact_bytes <= 0:
            return blocked("model_artifact_empty")
        envelope = pilot_budget.envelope(artifact_bytes)
        # Fresh standalone ledger: this is not a preview of a running Korgis
        # instance, and cannot authorize a subsequent reserve() or commit().
        manager = ResourceManager(
            resource_budget or ResourceBudget(None),
            host_observer=_FrozenObserver(measurement),
        )
        estimate = envelope.accounted_bytes
        if not envelope.complete or estimate is None:
            return blocked("pilot_envelope_incomplete")
        result = manager.preview_reservation(estimate)
        report["pilot_admission"] = {
            "scope": "standalone_single_runtime_snapshot",
            "model_disk_bytes": artifact_bytes,
            "resident_discount_applied": False,
            "envelope": envelope.as_dict(),
            **admission_metadata(result, estimate_bytes=estimate),
        }
        if result.decision is not AdmissionDecision.ADMIT:
            return blocked("pilot_admission_not_confirmed")

    report["status"] = "ready_for_bounded_pilot"
    report["reason"] = (
        "conservative_pilot_preview_not_rejected"
        if pilot_budget is not None else "binary_flags_and_host_headroom_observed"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--expected-binary-sha256")
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--pilot-cache-gib", type=int)
    parser.add_argument("--pilot-backend-overhead-bytes", type=int)
    parser.add_argument("--pilot-context-cache-bytes", type=int)
    parser.add_argument("--pilot-safety-margin-bytes", type=int)
    args = parser.parse_args(argv)

    values = (args.pilot_cache_gib, args.pilot_backend_overhead_bytes,
              args.pilot_context_cache_bytes, args.pilot_safety_margin_bytes)
    pilot_budget = None
    resource_budget = None
    if any(value is not None for value in values):
        if any(value is None for value in values):
            parser.error("all four pilot budget options are required together")
        try:
            pilot_budget = PilotBudget(*values)
            resource_budget = ResourcePolicySettings.from_environment().budget
        except ValueError:
            parser.error("invalid pilot or configured resource budget")
    result = preflight(
        args.binary, model_path=args.model_path,
        expected_binary_sha256=args.expected_binary_sha256,
        expected_model_sha256=args.expected_model_sha256,
        pilot_budget=pilot_budget, resource_budget=resource_budget,
    )
    serialized = json.dumps(result, sort_keys=True, separators=(",", ":"))
    if args.output is None:
        print(serialized)
    else:
        # Content is path-free; only the explicitly chosen output receives it.
        args.output.write_text(serialized + "\n", encoding="utf-8")
    return 0 if result["status"] == "ready_for_bounded_pilot" else 2


if __name__ == "__main__":
    raise SystemExit(main())
