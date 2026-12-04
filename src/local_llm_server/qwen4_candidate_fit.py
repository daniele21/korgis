"""Run the exact candidate's bounded no_alloc diagnostic, never inference.

Logical allocation estimates are intentionally not physical bounds. In
particular, simulated mapped weights, cache staging and allocator metadata
must not be treated as disjoint resident bytes or an admission discount.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from .artifact_verification import ArtifactVerificationStore
from .memory_envelope import MemoryComponent, MemoryEnvelope
from .qwen4_cache_budget import plan_cache
from .qwen4_candidate_preflight import candidate_identity, _MODEL_ID
from .qwen4_fit_probe import _host
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver

_MIB = 1024**2
_ESTIMATES = (
    "model_buffer_estimate_bytes", "kv_recurrent_estimate_bytes",
    "moe_cache_and_staging_estimate_bytes", "compute_buffer_estimate_bytes",
)
_BOUNDS = ("static_weights", "ple_working_set", "context_cache", "compute_peak",
           "host_maps_and_scales", "io_staging", "kernel_page_cache", "runtime_overhead")


def parse_candidate_fit(stdout: str, *, ctx_size: int, cache_mib: int, file_only: bool = False) -> dict:
    if len(stdout) > 4096:
        raise ValueError("invalid_candidate_fit_output")
    raw = json.loads(stdout)
    numbers = ("context_tokens", "ubatch_tokens", "cache_requested_bytes",
               *_ESTIMATES, "device_available_bytes", "device_recommended_bytes")
    if (not isinstance(raw, dict)
            or set(raw) != {"schema", "no_alloc", "inference_exercised", "file_only_geometry", *numbers}
            or raw["file_only_geometry"] is not file_only
            or raw["schema"] != "korgis-qwen4-candidate-fit-v1"
            or raw["no_alloc"] is not True or raw["inference_exercised"] is not False
            or any(type(raw[k]) is not int or not 0 <= raw[k] < 2**63 for k in numbers)
            or raw["context_tokens"] != ctx_size
            or not 1 <= raw["ubatch_tokens"] <= 8
            or raw["cache_requested_bytes"] != cache_mib*_MIB
            or any(raw[k] == 0 for k in _ESTIMATES)
            or raw["device_recommended_bytes"] == 0
            or raw["device_available_bytes"] > raw["device_recommended_bytes"]):
        raise ValueError("invalid_candidate_fit_output")
    return raw


def diagnostic_budget(native: dict, host: dict, settings: ResourcePolicySettings) -> dict:
    # Native no_alloc is not physical allocation evidence. Keep all required
    # physical bounds unknown; never subtract simulated mapped weights or
    # reuse a cache+staging total as an independent mandatory component.
    mandatory = MemoryEnvelope("candidate_physical_bounds",
        tuple(MemoryComponent(name, None, "unqualified") for name in _BOUNDS))
    host_available = host["available_memory_bytes"] if host["available_memory_source"] == "measured" else None
    plan = plan_cache(mandatory, host_available_bytes=host_available,
        metal_working_set_bytes=native["device_available_bytes"],
        configured_usable_bytes=settings.budget.usable_bytes,
        reserve_bytes=max(2*1024**3, settings.headroom_bytes),
        minimum_cache_bytes=_MIB, requested_cache_bytes=native["cache_requested_bytes"])
    return {"mandatory": mandatory.as_dict(), "plan": plan.as_dict(),
            "scope": "diagnostic_only_not_physical_bounds"}


def _eligible(host: dict) -> bool:
    return (host["derived_pressure"] == "normal"
            and host["available_memory_source"] == "measured"
            and host["swap_source"] == "measured"
            and isinstance(host["available_memory_bytes"], int)
            and host["available_memory_bytes"] >= 2*1024**3
            and isinstance(host["swap_used_bytes"], int))


def probe(candidate_dir: Path, *, expected_source: str, expected_tree: str,
          ctx_size: int, cache_mib: int, model_path: Path | None = None, file_only: bool = False) -> dict:
    report = {"schema": "korgis-qwen4-candidate-fit-report-v1", "status": "blocked",
              "reason": "not_checked", "load_authorized": False, "inference_exercised": False,
              "resident_discount_applied": False, "device_memory_safety_claim": False,
              "source": "native_no_alloc_estimates_not_physical_ram",
              "ctx_size": ctx_size, "cache_mib": cache_mib, "file_only_geometry": file_only, "identity": None,
              "model_manifest_sha256": None, "host_before": None, "host_after": None,
              "native_estimates": None, "automatic_cache_budget": None}
    observer = None
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        if type(ctx_size) is not int or ctx_size not in (1024, 4096, 8192):
            raise ValueError("unsupported_probe_context")
        if type(cache_mib) is not int or cache_mib not in (1024, 2048):
            raise ValueError("unsupported_candidate_cache_budget")
        report["identity"] = candidate_identity(candidate_dir, expected_source, expected_tree=expected_tree)
        if "candidate_fit_sha256" not in report["identity"]:
            raise ValueError("candidate_fit_not_available")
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
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        report["host_before"] = _host(observer)
        if not _eligible(report["host_before"]):
            raise ValueError("diagnostic_host_headroom_unavailable")
        binary = (candidate_dir / "bin" / "korgis-qwen4-candidate-fit").resolve()
        with tempfile.TemporaryDirectory(prefix="korgis-qwen4-fit-") as scratch:
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": scratch,
                   "TMPDIR": scratch, "LC_ALL": "C"}
            args = [str(binary), str(model_path.resolve()), str(ctx_size), str(cache_mib)]
            if file_only:
                args.append("--file-only")
            result = subprocess.run(args,
                cwd=scratch, env=env, capture_output=True, text=True, timeout=90, check=True)
        report["host_after"] = _host(observer)
        if not receipt.matches_file(model_path):
            raise ValueError("bundle_changed_during_probe")
        if not _eligible(report["host_after"]):
            raise ValueError("diagnostic_host_headroom_unavailable_after_probe")
        if report["host_after"]["swap_used_bytes"] > report["host_before"]["swap_used_bytes"] + 128*_MIB:
            raise ValueError("diagnostic_swap_growth")
        native = parse_candidate_fit(result.stdout, ctx_size=ctx_size, cache_mib=cache_mib, file_only=file_only)
        report["native_estimates"] = native
        report["automatic_cache_budget"] = diagnostic_budget(native, report["host_after"], settings)
        report.update(status="estimated", reason="diagnostic_only")
    except ValueError as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "invalid_candidate_fit"
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, AttributeError):
        report["reason"] = "candidate_fit_unavailable_or_failed"
    finally:
        if observer is not None and report["host_after"] is None:
            report["host_after"] = _host(observer)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-tree", required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--cache-mib", type=int, default=1024)
    parser.add_argument("--file-only", action="store_true", help="Estimate compact expert and PLE graph; no physical claim")
    args = parser.parse_args(argv)
    report = probe(args.candidate_dir.expanduser(), expected_source=args.expected_source,
        expected_tree=args.expected_tree, ctx_size=args.ctx_size, cache_mib=args.cache_mib,
        model_path=args.model_path.expanduser() if args.model_path else None, file_only=args.file_only)
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0 if report["status"] == "estimated" else 2


if __name__ == "__main__":
    raise SystemExit(main())
