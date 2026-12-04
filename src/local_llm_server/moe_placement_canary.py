"""Small, locally verified MoE placement canary; no admission discount.

Default is a read-only canonical admission preview. Explicit --execute
uses the existing product runtime owner and live ResourceManager.
This is a checkpoint observation, not continuous load-peak evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from .artifact_identity import sha256_file
from .artifact_verification import ArtifactVerificationStore
from .config import build_config
from .llama_server_compat import LLAMA_CPP_V111_RELEASE_COMMIT, validate_llama_server_binary
from .memory_envelope import resident_memory_envelope
from .product_runtime_manager import ProductRuntimeManager
from .resource_manager import AdmissionDecision, ResourceManager
from .resource_observation import resource_observation_payload
from .resource_policy import ResourcePolicySettings
from .resources import ResourceValueSource, classify_memory_pressure
from .resources_macos import MacOSResourceObserver
from .runtime_admission import admission_metadata

_MODEL = "olmoe-1b-7b-0924-instruct-q4km-pilot"
_LOGICAL_ID = "allenai/OLMoE-1B-7B-0924-Instruct-GGUF"
_SHA256 = "8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f"
_GIB = 1024**3
_SWAP_DELTA_LIMIT = 256 * 1024**2


def _snapshot(observer: Any) -> dict:
    observation = observer.snapshot()
    return {
        "available_memory_bytes": observation.available_memory_bytes.value,
        "available_memory_source": observation.available_memory_bytes.source.value,
        "swap_used_bytes": observation.swap_used_bytes.value,
        "swap_source": observation.swap_used_bytes.source.value,
        "pressure": classify_memory_pressure(observation).value,
    }


def _safe_host(sample: dict, baseline_swap: int | None = None) -> bool:
    swap = sample.get("swap_used_bytes")
    return (
        sample.get("pressure") == "normal"
        and sample.get("available_memory_source") == ResourceValueSource.MEASURED.value
        and type(sample.get("available_memory_bytes")) is int
        and sample["available_memory_bytes"] > 0
        and sample.get("swap_source") == ResourceValueSource.MEASURED.value
        and type(swap) is int and swap >= 0
        and (baseline_swap is None or swap - baseline_swap <= _SWAP_DELTA_LIMIT)
    )


def _overrides(model_path: Path, binary: Path, placement: str, artifact_bytes: int) -> dict:
    if placement not in ("auto", "cpu"):
        raise ValueError("invalid_expert_placement")
    if type(artifact_bytes) is not int or not 0 < artifact_bytes <= 5 * _GIB:
        raise ValueError("canary_artifact_size_outside_bound")
    return {
        "model_path": str(model_path), "backend": "llama_server", "no_download": True,
        "llama_server_bin": str(binary), "artifact_sha256": _SHA256,
        "ctx_size": 1024, "n_batch": 128, "n_ubatch": 128, "max_concurrent_requests": 1,
        "llama_server_gpu_layers": "all", "llama_server_fit": False,
        "llama_server_load_mode": "mmap", "llama_server_lazy_mode": "on",
        "llama_server_expert_placement": placement, "llama_server_cache_ram_mib": 0,
        "enable_thinking": False, "show_thinking": False, "multimodal": False,
        "startup_timeout": 120, "timeout": 90,
        # Configured conservative experiment allowances, not measured peaks.
        # Full on-disk weight bytes are retained. The host guard adds its own reserve.
        "resource_model_weights_bytes": artifact_bytes,
        "resource_backend_overhead_bytes": _GIB,
        "resource_context_cache_bytes": _GIB // 2,
        "resource_safety_margin_bytes": _GIB // 2,
    }


def run_canary(
    model_path: Path, install_dir: Path, *, placement: str, execute: bool = False,
) -> dict:
    report = {
        "schema": "korgis-small-moe-placement-canary-v1", "status": "blocked",
        "reason": "not_checked", "model": _MODEL, "placement": placement,
        "artifact_sha256": None, "backend_binary_sha256": None,
        "backend_commit": LLAMA_CPP_V111_RELEASE_COMMIT,
        "requested_execution": execute, "inference_exercised": False,
        "resident_discount_applied": False, "device_memory_safety_claim": False,
        "startup_peak_measured": False, "continuous_pressure_monitoring": False,
        "host_before": None, "admission_preview": None, "checkpoints": [],
        "cleanup_complete": None, "load_seconds": None, "request_seconds": None,
    }
    manager = None
    resources = None
    observer = None
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        if any(key.startswith(("LLAMA_", "LOCAL_LLM_RESOURCE_")) for key in os.environ):
            raise ValueError("unreviewed_runtime_environment_override")
        receipt = ArtifactVerificationStore().valid_for_file(_LOGICAL_ID, model_path)
        if receipt is None or receipt.shards or receipt.sha256 != _SHA256:
            raise ValueError("pinned_canary_artifact_receipt_required")
        report["artifact_sha256"] = receipt.sha256
        metadata = json.loads((install_dir / "build-identity.json").read_text(encoding="utf-8"))
        binary = install_dir / "bin" / "llama-server"
        digest = sha256_file(binary)
        if (metadata.get("source_commit") != LLAMA_CPP_V111_RELEASE_COMMIT
                or metadata.get("backend") != "metal" or metadata.get("binary_sha256") != digest):
            raise ValueError("pinned_backend_identity_required")
        if not validate_llama_server_binary(binary).exact_v111_release:
            raise ValueError("pinned_backend_version_required")
        report["backend_binary_sha256"] = digest
        explicit = _overrides(model_path, binary, placement, receipt.size_bytes)
        cfg = build_config(model=_MODEL, **explicit)
        if (cfg.get("model_id") != _LOGICAL_ID or cfg.get("artifact_sha256") != _SHA256
                or cfg.get("mmproj_path") or cfg.get("resource_estimate_bytes") is not None
                or any(cfg.get(key) is not None for key in (
                    "llama_server_moe_stream_cache_gib", "llama_server_moe_stream_io_threads",
                    "llama_server_moe_cache_mib", "llama_server_moe_cache_cpu_share",
                ))):
            raise ValueError("unexpected_canary_configuration")
        envelope = resident_memory_envelope(cfg)
        if not envelope.complete or envelope.accounted_bytes is None:
            raise ValueError("complete_conservative_envelope_required")
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        report["host_before"] = _snapshot(observer)
        if not _safe_host(report["host_before"]):
            raise ValueError("host_observation_not_qualified")
        resources = ResourceManager(settings.budget, host_observer=observer)
        decision = resources.preview_reservation(envelope.accounted_bytes)
        report["admission_preview"] = {
            **admission_metadata(decision, estimate_bytes=envelope.accounted_bytes),
            "envelope": envelope.as_dict(), "scope": "standalone",
        }
        if decision.decision != AdmissionDecision.ADMIT:
            raise ValueError("canonical_admission_refused")
        if not execute:
            report.update(status="preview_admitted", reason="no_execution_requested")
            return report
        # The real manager reserves and commits against fresh observations.
        # No cache, no forced eviction, no fallback to another binary or model.
        if not receipt.matches_file(model_path) or sha256_file(binary) != digest:
            raise ValueError("artifact_or_binary_changed")
        manager = ProductRuntimeManager(default_model=_MODEL, resource_manager=resources)
        started = time.monotonic()
        runtime, loaded = manager.load(_MODEL, **explicit)
        report["load_seconds"] = time.monotonic() - started
        if not loaded:
            raise RuntimeError("fresh_load_required")
        baseline_swap = report["host_before"]["swap_used_bytes"]
        sample = _snapshot(observer)
        report["checkpoints"].append({
            "phase": "ready", "host": sample,
            "resources": resource_observation_payload(manager, observer=observer),
        })
        if not _safe_host(sample, baseline_swap):
            raise RuntimeError("ready_host_guard_refused")
        from fastapi.testclient import TestClient

        from .product_composition import install_product_http_stack
        from .server import ServerSettings, create_app

        app = create_app(manager, settings=ServerSettings(enable_admin_api=True, inference_cache_max_entries=0))
        app.state.resource_policy_settings = settings
        install_product_http_stack(app)
        with TestClient(app) as client:
            started = time.monotonic()
            response = client.post("/v1/chat/completions", json={
                "model": runtime.key, "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16, "temperature": 0.0, "stream": False,
            })
            report["request_seconds"] = time.monotonic() - started
            response.raise_for_status()
            body = response.json()
            if not isinstance(body.get("choices"), list) or not body["choices"]:
                raise RuntimeError("inference_response_missing")
            report["inference_exercised"] = True
            sample = _snapshot(observer)
            report["checkpoints"].append({
                "phase": "after_request", "host": sample,
                "resources": resource_observation_payload(manager, observer=observer),
            })
            if not _safe_host(sample, baseline_swap):
                raise RuntimeError("request_host_guard_refused")
            client.delete(f"/api/v1/models/{runtime.key}").raise_for_status()
        report.update(status="observed", reason="one_bounded_lifecycle_completed")
    except (ValueError, RuntimeError) as exc:
        # Keep bounded known codes only; never expose paths or native log text.
        code = str(exc)
        report.update(status="failed" if manager is not None else "blocked",
                      reason=code if code.isidentifier() and len(code) <= 80 else type(exc).__name__)
    except Exception as exc:
        report.update(status="failed" if manager is not None else "blocked", reason=type(exc).__name__)
    finally:
        if manager is not None:
            try:
                manager.shutdown()
                report["cleanup_complete"] = not manager.list() and not resources.snapshot()
                report["checkpoints"].append({"phase": "after_cleanup", "host": _snapshot(observer)})
                if not report["cleanup_complete"]:
                    report.update(status="failed", reason="cleanup_incomplete")
            except Exception:
                report.update(status="failed", reason="cleanup_failed", cleanup_complete=False)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--install-dir", required=True, type=Path)
    parser.add_argument("--placement", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--execute", action="store_true", help="Run one managed cycle only if all guards pass")
    args = parser.parse_args(argv)
    report = run_canary(args.model_path.expanduser(), args.install_dir.expanduser(),
                        placement=args.placement, execute=args.execute)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] in ("preview_admitted", "observed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
