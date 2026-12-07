"""Read-only qualification of a patched Qwen candidate, never model execution.

The receipt is local build evidence, not an authorization or signature.
No subprocess, reservation, model load, download, or resident discount.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
from pathlib import Path
from typing import Any

from .artifact_identity import sha256_file
from .artifact_verification import ArtifactVerificationStore
from .llama_server_compat import LLAMA_CPP_V111_RELEASE_COMMIT
from .memory_envelope import resident_memory_envelope
from .qwen4_fit_probe import _host
from .qwen4_gguf_inventory import inventory
from .resource_manager import ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver
from .runtime_admission import admission_metadata

_MODEL_ID = "unsloth/Qwen4-35B-A3B-GGUF"
_REQUIRED_FLAGS = {"--load-mode", "--lazy-mode", "--cpu-moe", "--no-repack",
                   "--moe-cache-mib", "--moe-cache-cpu-share", "--parallel"}
_MIB = 1024**2


def _hex(value: object, size: int) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{%d}" % size, value) is not None


def candidate_identity(directory: Path, expected_source: str, *, expected_tree: str | None = None) -> dict:
    """Check exact expected build provenance and executable bytes, without running it."""
    if not _hex(expected_source, 40):
        raise ValueError("expected_source_commit_required")
    receipt = directory / "candidate-identity.json"
    if receipt.is_symlink() or receipt.stat().st_size > 16384:
        raise ValueError("invalid_candidate_receipt")
    data = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invalid_candidate_receipt")
    if (data.get("schema") != "korgis-qwen4-experimental-build-v1"
            or data.get("backend") != "metal"
            or data.get("upstream_commit") != LLAMA_CPP_V111_RELEASE_COMMIT
            or data.get("korgis_checkout_commit") != expected_source
            or not _hex(data.get("korgis_checkout_tree"), 40)
            or not _hex(data.get("patched_source_commit"), 40)
            or data.get("patched_source_commit") == LLAMA_CPP_V111_RELEASE_COMMIT
            or not _hex(data.get("patched_source_tree"), 40)
            or not _hex(data.get("binary_sha256"), 64)
            or data.get("official_release") is not False
            or data.get("model_inference_exercised") is not False
            or data.get("device_memory_safety_claim") is not False):
        raise ValueError("candidate_identity_mismatch")
    flags = data.get("verified_cli_flags")
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags) or not (
        _REQUIRED_FLAGS <= set(flags)
    ):
        raise ValueError("candidate_cli_evidence_missing")
    binary = directory / "bin" / "llama-server-qwen4-experimental"
    if binary.is_symlink() or not binary.is_file() or sha256_file(binary) != data["binary_sha256"]:
        raise ValueError("candidate_binary_digest_mismatch")
    if expected_tree is not None and (not _hex(expected_tree, 40) or data["korgis_checkout_tree"] != expected_tree):
        raise ValueError("candidate_tree_mismatch")
    smoke_digest = data.get("device_smoke_sha256")
    if smoke_digest is not None:
        smoke = directory / "bin" / "korgis-qwen4-device-smoke"
        if (not _hex(smoke_digest, 64) or smoke.is_symlink() or not smoke.is_file()
                or sha256_file(smoke) != smoke_digest):
            raise ValueError("candidate_smoke_digest_mismatch")
    fit_digest = data.get("candidate_fit_sha256")
    if fit_digest is not None:
        fit = directory / "bin" / "korgis-qwen4-candidate-fit"
        if (not _hex(fit_digest, 64) or fit.is_symlink() or not fit.is_file()
                or sha256_file(fit) != fit_digest):
            raise ValueError("candidate_fit_digest_mismatch")
    # Whitelist public fields. Never copy arbitrary receipt keys or paths.
    result = {key: data[key] for key in (
        "upstream_commit", "patched_source_commit", "patched_source_tree",
        "korgis_checkout_commit", "korgis_checkout_tree", "binary_sha256", "backend",
    )}
    if smoke_digest is not None:
        result["device_smoke_sha256"] = smoke_digest
    if fit_digest is not None:
        result["candidate_fit_sha256"] = fit_digest
    if data.get("guarded_http") is True:
        result["guarded_http"] = True
    return result


def working_set_description(data: dict, cache_mib: int) -> dict:
    """Separate disk payload from unknown physical costs; never estimate a safe total."""
    if type(cache_mib) is not int or cache_mib not in (1024, 2048):
        raise ValueError("unsupported_candidate_cache_budget")
    layout = data["streaming_layout"]
    if layout["all_detected_routed_groups_complete"] is not True:
        raise ValueError("incomplete_detected_expert_layout")
    keys = ("artifact_file_bytes", "tensor_payload_bytes", "routed_expert_payload_bytes",
            "ple_table_payload_bytes", "other_non_ple_non_routed_payload_bytes")
    values = {key: data[key] for key in keys}
    if any(type(n) is not int or n < 0 for n in values.values()):
        raise ValueError("invalid_payload_accounting")
    if (values["tensor_payload_bytes"] > values["artifact_file_bytes"]
            or sum(values[key] for key in keys[2:]) != values["tensor_payload_bytes"]):
        raise ValueError("invalid_payload_accounting")
    floor = layout["shared_bank_weight_only_floor_bytes"]
    if type(floor) is not int or floor <= 0 or floor > cache_mib * _MIB:
        raise ValueError("candidate_cache_below_weight_only_floor")
    return {
        "source": "metadata_and_configured_bounds_not_physical_ram",
        **values,
        "device_cache_budget_bytes": cache_mib * _MIB,
        "shared_bank_weight_only_floor_bytes": floor,
        "io_staging_ceiling_bytes": 64 * _MIB,
        "kv_and_recurrent_bytes": None,
        "compute_peak_bytes": None,
        "host_maps_and_scales_bytes": None,
        "ple_working_set_bytes": None,
        "kernel_page_cache_bytes": None,
        "physical_peak_bytes": None,
        "qualified_working_set_bytes": None,
        "all_model_layers_qualified": False,
        "admission_discount_allowed": False,
    }


def preflight(model_path: Path | None, candidate_dir: Path, *, expected_source: str,
              cache_mib: int, expected_tree: str | None = None) -> dict:
    report: dict[str, Any] = {
        "schema": "korgis-qwen4-candidate-preflight-v1", "status": "blocked",
        "reason": "not_checked", "load_authorized": False, "inference_exercised": False,
        "resident_discount_applied": False, "device_memory_safety_claim": False,
        "identity": None, "model_manifest_sha256": None, "working_set": None,
        "host": None, "conservative_admission_preview": None,
    }
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        report["identity"] = candidate_identity(candidate_dir, expected_source, expected_tree=expected_tree)
        store = ArtifactVerificationStore()
        if model_path is None:
            existing = store.load(_MODEL_ID)
            if existing is None:
                raise ValueError("verified_qwen4_bundle_required")
            model_path = Path(existing.artifact_path)
        receipt = store.valid_for_file(_MODEL_ID, model_path)
        if receipt is None or len(receipt.shards) != 2:
            raise ValueError("verified_qwen4_bundle_required")
        report["model_manifest_sha256"] = receipt.sha256
        description = inventory(model_path)
        if description["status"] != "described" or not receipt.matches_file(model_path):
            raise ValueError("verified_inventory_unavailable")
        data = description["inventory"]
        if data["artifact_file_bytes"] != receipt.size_bytes:
            raise ValueError("artifact_size_mismatch")
        report["working_set"] = working_set_description(data, cache_mib)
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        report["host"] = _host(observer)
        # Keep the canonical full artifact and cache accounting. Unknown context,
        # scratch and safety margin remain missing, not zero or admission credit.
        envelope = resident_memory_envelope({
            "model_path": str(model_path), "resource_model_weights_bytes": receipt.size_bytes,
            "llama_server_moe_cache_mib": cache_mib,
        })
        manager = ResourceManager(settings.budget, host_observer=observer)
        estimate = envelope.accounted_bytes
        decision = manager.preview_reservation(estimate) if estimate is not None else None
        report["conservative_admission_preview"] = {
            "scope": "standalone_partial_floor_not_live_reservation",
            "envelope": envelope.as_dict(), "load_authorized": False,
            **admission_metadata(decision, estimate_bytes=estimate),
        }
        if report["host"]["derived_pressure"] != "normal":
            raise ValueError("host_pressure_not_normal")
        report.update(status="described", reason="diagnostic_only")
    except ValueError as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "invalid_preflight"
    except (OSError, KeyError, TypeError, AttributeError):
        report["reason"] = "candidate_preflight_unavailable"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Override the locally verified bundle path")
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--expected-source", required=True, help="Exact Korgis candidate build checkout SHA")
    parser.add_argument("--expected-tree", help="Exact independently verified Korgis build tree SHA")
    parser.add_argument("--cache-mib", type=int, choices=(1024, 2048), default=1024)
    args = parser.parse_args(argv)
    result = preflight(args.model_path.expanduser() if args.model_path else None,
                       args.candidate_dir.expanduser(), expected_source=args.expected_source,
                       expected_tree=args.expected_tree, cache_mib=args.cache_mib)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "described" else 2


if __name__ == "__main__":
    raise SystemExit(main())
