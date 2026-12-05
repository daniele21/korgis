"""Pinned Qwen4 native allocation-estimate diagnostic; never authorizes inference.

Uses llama-fit-params --fit-print on, whose v1.1.1 implementation creates
a no_alloc model and a diagnostic context. Estimates are not observed RSS,
unified-memory peak or a Korgis admission input.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

from .artifact_identity import sha256_file
from .artifact_verification import ArtifactVerificationStore
from .qwen4_gguf_inventory import inventory
from .llama_server_compat import LLAMA_CPP_V111_RELEASE_COMMIT, parse_llama_server_version
from .resources import classify_memory_pressure
from .memory_envelope import resident_memory_envelope
from .resource_manager import ResourceManager
from .resource_policy import ResourcePolicySettings
from .runtime_admission import admission_metadata
from .resources_macos import MacOSResourceObserver

_MODEL_ID = "unsloth/Qwen4-35B-A3B-GGUF"
_ROW = re.compile(r"([A-Za-z0-9_.-]{1,32})\s+(\d{1,9})\s+(\d{1,9})\s+(\d{1,9})")
_MIB = 1024**2


def parse_fit_rows(stdout: str) -> list[dict[str, object]]:
    rows = []
    seen = set()
    for line in stdout.splitlines():
        if not line.strip():
            continue
        match = _ROW.fullmatch(line.strip())
        if not match or match[1] in seen or len(rows) >= 16:
            raise ValueError("unexpected_native_fit_output")
        seen.add(match[1])
        rows.append({"device": match[1], "model_estimate_bytes": int(match[2]) * _MIB,
                     "context_estimate_bytes": int(match[3]) * _MIB,
                     "compute_estimate_bytes": int(match[4]) * _MIB})
    if "Host" not in seen or len(rows) < 2:
        raise ValueError("native_fit_device_rows_unavailable")
    return rows


def parse_full_fit_rows(stdout: str) -> list[dict[str, object]]:
    lines = stdout.splitlines()
    if not lines or lines[0] != "korgis-fit-buffers-v1\tbytes" or not 3 <= len(lines) <= 65:
        raise ValueError("unexpected_full_fit_output")
    rows = []
    seen = set()
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) != 5:
            raise ValueError("unexpected_full_fit_output")
        kind, name, *sizes = parts
        if (kind not in ("device", "host", "buffer")
                or not re.fullmatch(r"[A-Za-z0-9_. -]{1,64}", name)
                or (kind, name) in seen
                or any(not re.fullmatch(r"[0-9]{1,19}", size) or int(size) >= 2**63 for size in sizes)):
            raise ValueError("unexpected_full_fit_output")
        seen.add((kind, name))
        rows.append({"kind": kind, "device": name, "model_estimate_bytes": int(sizes[0]),
                     "context_estimate_bytes": int(sizes[1]), "compute_estimate_bytes": int(sizes[2])})
    if sum(row["kind"] == "host" for row in rows) != 1 or not any(
        row["kind"] == "device" for row in rows
    ):
        raise ValueError("full_fit_device_rows_unavailable")
    return rows


def estimate_coverage(rows: list[dict[str, object]], payload_bytes: int, *, full: bool) -> dict:
    model = sum(int(row["model_estimate_bytes"]) for row in rows)
    return {
        "scope": "all_reported_buffer_types" if full else "device_and_host_only",
        "native_effective_load_mode": "none_for_no_alloc",
        "serialized_tensor_payload_bytes": payload_bytes,
        "reported_model_buffer_bytes": model,
        "payload_minus_reported_model_bytes": payload_bytes - model,
        "unassigned_buffer_types_included": full,
        "physical_residency_measured": False,
        "cache_effectiveness_measured": False,
        "admission_discount_allowed": False,
    }


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=timeout)


def _host(observer: Any) -> dict:
    snapshot = observer.snapshot()
    return {
        "available_memory_bytes": snapshot.available_memory_bytes.value,
        "available_memory_source": snapshot.available_memory_bytes.source.value,
        "total_memory_bytes": snapshot.total_memory_bytes.value,
        "swap_used_bytes": snapshot.swap_used_bytes.value,
        "swap_source": snapshot.swap_used_bytes.source.value,
        "derived_pressure": classify_memory_pressure(snapshot).value,
    }


def _placement_args(expert_placement: str, moe_cache_mib: int) -> list[str]:
    if expert_placement not in ("metal", "cpu"):
        raise ValueError("unsupported_expert_placement")
    if type(moe_cache_mib) is not int or moe_cache_mib not in (0, 1024, 2048):
        raise ValueError("unsupported_diagnostic_cache_budget")
    if moe_cache_mib and expert_placement != "cpu":
        raise ValueError("diagnostic_cache_requires_cpu_experts")
    if expert_placement == "metal":
        return []
    return ["--cpu-moe", *(["--moe-cache-mib", str(moe_cache_mib),
                            "--moe-cache-cpu-share", "0"] if moe_cache_mib else [])]


def probe(
    model_path: Path, install_dir: Path, *, ctx_size: int,
    expert_placement: str = "metal", moe_cache_mib: int = 0, full_buffers: bool = False,
) -> dict:
    report = {
        "schema": "korgis-qwen4-native-fit-v1", "status": "blocked",
        "reason": "not_checked", "load_authorized": False, "inference_exercised": False,
        "resident_discount_applied": False, "device_memory_safety_claim": False,
        "source": "native_estimate_not_measured", "ctx_size": ctx_size,
        "model_manifest_sha256": None, "artifact_size_bytes": None,
        "fit_binary_sha256": None, "backend_commit": LLAMA_CPP_V111_RELEASE_COMMIT,
        "host_before": None, "host_after": None, "device_estimates": None,
        "expert_placement": expert_placement, "conservative_admission_preview": None,
        "diagnostic_moe_cache_mib": moe_cache_mib,
        "cache_effectiveness_measured": False, "bounded_ssd_cache_claim": False,
        "buffer_estimates": None, "estimate_coverage": None,
        "full_buffer_diagnostic": full_buffers, "full_fit_source_sha256": None,
    }
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        if type(ctx_size) is not int or ctx_size not in (1024, 4096, 8192):
            raise ValueError("unsupported_probe_context")
        placement_args = _placement_args(expert_placement, moe_cache_mib)
        if any(key.startswith("LLAMA_ARG_") for key in os.environ):
            raise ValueError("native_environment_override_present")
        receipt = ArtifactVerificationStore().valid_for_file(_MODEL_ID, model_path)
        if receipt is None or len(receipt.shards) != 2:
            raise ValueError("verified_qwen4_bundle_required")
        report.update(model_manifest_sha256=receipt.sha256, artifact_size_bytes=receipt.size_bytes)
        metadata = json.loads((install_dir / "build-identity.json").read_text(encoding="utf-8"))
        if metadata.get("source_commit") != LLAMA_CPP_V111_RELEASE_COMMIT or metadata.get("backend") != "metal":
            raise ValueError("wrong_installer_source")
        if full_buffers:
            source_digest = metadata.get("full_fit_source_sha256")
            if not isinstance(source_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", source_digest):
                raise ValueError("full_fit_diagnostic_not_installed")
            report["full_fit_source_sha256"] = source_digest
        binary = install_dir / "bin" / ("korgis-fit-buffers" if full_buffers else "llama-fit-params")
        digest = sha256_file(binary)
        if digest != metadata.get("full_fit_binary_sha256" if full_buffers else "fit_binary_sha256"):
            raise ValueError("fit_binary_digest_mismatch")
        report["fit_binary_sha256"] = digest
        observer = MacOSResourceObserver()
        report["host_before"] = _host(observer)
        if report["host_before"]["derived_pressure"] != "normal":
            raise ValueError("host_pressure_not_normal")
        version = _run([str(binary), "--version"], 10)
        identity = parse_llama_server_version(version.stdout + "\n" + version.stderr)
        if identity is None or not identity.matches_v111_release:
            raise ValueError("fit_binary_identity_mismatch")
        # No model download, server listener, native fit application or inference.
        # Fixed all-layer request; this is not the eventual auto-fit runtime.
        result = _run([
            str(binary), "--model", str(model_path), "--fit-print", "on",
            "--load-mode", "mmap", "--lazy-mode", "on", "--gpu-layers", "all",
            "--ctx-size", str(ctx_size), "--parallel", "1",
            "--batch-size", "128", "--ubatch-size", "128", "--flash-attn", "on",
            *placement_args,
        ], 90)
        report["host_after"] = _host(observer)
        if not receipt.matches_file(model_path):
            raise ValueError("bundle_changed_during_probe")
        if report["host_after"]["derived_pressure"] != "normal":
            raise ValueError("host_pressure_not_normal_after_probe")
        rows = parse_full_fit_rows(result.stdout) if full_buffers else parse_fit_rows(result.stdout)
        description = inventory(model_path)
        if description["status"] != "described" or not receipt.matches_file(model_path):
            raise ValueError("verified_inventory_unavailable")
        report["estimate_coverage"] = estimate_coverage(
            rows, description["inventory"]["tensor_payload_bytes"], full=full_buffers,
        )
        report["buffer_estimates"] = rows if full_buffers else None
        report["conservative_admission_preview"] = _admission_preview(
            model_path, rows, observer, moe_cache_mib=moe_cache_mib,
        )
        report.update(status="estimated", reason="diagnostic_only",
                      device_estimates=[row for row in rows if row.get("kind") != "buffer"],
                      effective_probe_settings={"gpu_layers": "all", "load_mode": "mmap",
                                                "lazy_mode": "on", "parallel": 1,
                                                "cpu_moe": expert_placement == "cpu",
                                                "moe_cache_mib": moe_cache_mib,
                                                "moe_cache_cpu_share": 0.0 if moe_cache_mib else None,
                                                "batch_size": 128, "ubatch_size": 128,
                                                "flash_attn": True})
    except ValueError as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "invalid_probe"
    except (OSError, subprocess.SubprocessError, TypeError, AttributeError):
        report["reason"] = "native_probe_unavailable_or_failed"
    return report


def _admission_preview(
    model_path: Path, rows: list[dict[str, object]], observer: Any, *, moe_cache_mib: int = 0,
) -> dict:
    # Native model estimates can include mapped lazy bytes, and must never
    # reduce the existing all-shard estimate. This is a standalone preview,
    # not a live reservation or a calibrated envelope.
    context = sum(int(row["context_estimate_bytes"]) for row in rows)
    compute = sum(int(row["compute_estimate_bytes"]) for row in rows)
    envelope = resident_memory_envelope({
        "model_path": str(model_path),
        "resource_context_cache_bytes": context,
        "resource_backend_overhead_bytes": compute,
        # Native no_alloc may omit physical cache costs. Account for the full
        # requested cache capacity separately even if that is conservative.
        **({"llama_server_moe_cache_mib": moe_cache_mib} if moe_cache_mib else {}),
    })
    estimate = envelope.accounted_bytes
    manager = ResourceManager(ResourcePolicySettings.from_environment().budget,
                              host_observer=observer)
    decision = manager.preview_reservation(estimate) if estimate is not None else None
    return {
        "scope": "standalone_single_runtime_preview",
        "envelope": envelope.as_dict(),
        "native_compute_included_as_partial_overhead": True,
        "load_authorized": False,
        "resident_discount_applied": False,
        **admission_metadata(decision, estimate_bytes=estimate),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--install-dir", required=True, type=Path)
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--expert-placement", choices=("metal", "cpu"), default="metal")
    parser.add_argument("--full-buffers", action="store_true",
                        help="Require the separate all-buffer diagnostic; never silently fall back")
    parser.add_argument("--moe-cache-mib", type=int, choices=(0, 1024, 2048), default=0,
                        help="Diagnostic only: native GPU cache for CPU-mapped experts")
    args = parser.parse_args(argv)
    result = probe(args.model_path.expanduser(), args.install_dir.expanduser(),
                   ctx_size=args.ctx_size, expert_placement=args.expert_placement,
                   moe_cache_mib=args.moe_cache_mib, full_buffers=args.full_buffers)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "estimated" else 2


if __name__ == "__main__":
    raise SystemExit(main())
