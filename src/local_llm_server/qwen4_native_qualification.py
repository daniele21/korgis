"""Fixed native Mac calibration suite; no serving, model download or admission bypass."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .artifact_identity import sha256_file
from .artifact_verification import ArtifactVerificationStore
from .gguf_artifacts import gguf_shard_paths
from .gguf_metadata import bundle_headers
from .memory_envelope import resident_memory_envelope
from .qwen4_candidate_fit import _eligible
from .qwen4_component_sample import _check_stamp, inspect_local_bundle, select_range
from .qwen4_fit_probe import _host
from .qwen4_gguf_inventory import inventory
from .resource_manager import AdmissionDecision, ReservationKind, ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver
from .resources_macos_native import read_native_process_counters
from .runtime_admission import admission_metadata

_MIB = 1024**2
_SIZES = (8, 32, 128, 256)
_UPSTREAM = "1579b02545274244eb159d204218d8dfab37baf0"
_MANIFEST = "ec0f689348a300bad004fb50feccb67914a5ca1263111c33d544a2f2d82e250c"
_PAYLOAD = ("static", "ple", "experts")
_OVERHEAD = 256 * _MIB
_BIN = "korgis-qwen4-buffer-calibration"


def verify_candidate(root: Path, source: str, tree: str, digest: str, *, payload: bool) -> Path:
    binary, identity = root / _BIN, root / "identity.json"
    if (identity.is_symlink() or binary.is_symlink() or not binary.is_file()
            or identity.stat().st_size > 8192
            or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError("invalid_native_calibration_artifact")
    data = json.loads(identity.read_text())
    expected = {"schema": "korgis-native-buffer-calibration-artifact-v1",
                "korgis_checkout_commit": source, "korgis_checkout_tree": tree,
                "upstream_commit": _UPSTREAM, "binary_sha256": digest,
                "backend": "metal", "allowed_mib": list(_SIZES),
                "model_loaded": False, "inference_exercised": False, "load_authorized": False}
    if payload:
        expected["payload_modes"] = list(_PAYLOAD)
    if data != expected or sha256_file(binary) != digest:
        raise ValueError("native_calibration_identity_mismatch")
    return binary.resolve()


def payload_plan(data: dict, headers) -> list[tuple[str, int, int, int, int]]:
    i, offset, size = select_range("static_sample", data, headers)
    row = data["ple_row_layout"]
    expert = data["streaming_layout"]["layers"][0]["ranges"]["down"]
    if data["streaming_layout"]["all_detected_routed_groups_complete"] is not True:
        raise ValueError("incomplete_expert_layout")
    result = [
        ("static", i, offset, size, size),
        ("ple", row["shard_index"], row["file_offset_bytes"],
         row["row_count"] * row["row_stride_bytes"], row["row_stride_bytes"]),
        ("experts", expert["shard_index"], expert["file_offset_bytes"],
         expert["tensor_bytes"], expert["expert_stride_bytes"]),
    ]
    for kind, i, offset, span, stride in result:
        if (not all(type(n) is int for n in (i, offset, span, stride))
                or not 0 <= i < len(headers) or offset < 0
                or not 0 < stride <= 8*_MIB or span % stride
                or offset+span > headers[i].file_bytes
                or (span != stride if kind == "static" else not 2 <= span//stride <= 2**32-1)):
            raise ValueError("invalid_native_payload_plan")
    return result


def parse_report(raw: str, mode: str, size: int) -> dict:
    if len(raw) > 8192:
        raise ValueError("native_report_oversized")
    data = json.loads(raw)
    payload = mode in _PAYLOAD
    schema = "korgis-native-payload-calibration-v1" if payload else "korgis-native-buffer-calibration-v1"
    if (not isinstance(data, dict) or data.get("schema") != schema or data.get("backend") != "metal"
            or data.get("paravirtual_device") is not False
            or data.get("requested_bytes") != size
            or type(data.get("backend_buffer_bytes")) is not int
            or not size <= data["backend_buffer_bytes"] <= size+65536
            or data.get("copy_verified") is not True
            or any(data.get(k) is not False for k in ("model_loaded", "inference_exercised", "load_authorized"))
            or "physical_upper_bound" not in data or data["physical_upper_bound"] is not None):
        raise ValueError("invalid_native_calibration_report")
    if payload:
        if (data.get("component") != mode or data.get("selected_count") != (1 if mode == "static" else 2)
                or type(data.get("staging_bytes")) is not int
                or not 0 < data["staging_bytes"] <= 80*_MIB):
            raise ValueError("invalid_native_payload_report")
    elif data.get("staging_cap_bytes") != _MIB:
        raise ValueError("invalid_native_staging")
    for phase in ("before", "allocated", "touched", "released"):
        item = data[phase]
        footprint, available, total = (item[k] for k in (
            "process_physical_footprint_bytes", "device_available_bytes",
            "device_total_or_recommended_bytes"))
        if (not all(type(n) is int and n >= 0 for n in (footprint, available, total))
                or not 0 <= available <= total or total == 0
                or not 0 < footprint <= size+_OVERHEAD):
            raise ValueError("native_observation_unavailable_or_exceeded")
    return data


def require_host(current: dict, baseline: dict, reserve: int) -> None:
    if not _eligible(current) or current["available_memory_bytes"] < reserve:
        raise ValueError("native_host_pressure_or_headroom")
    if current["swap_used_bytes"] > baseline["swap_used_bytes"] + 128*_MIB:
        raise ValueError("native_swap_growth")


def run_case(binary: Path, mode: str, size: int, *, manager, observe,
             baseline: dict, reserve: int, args=(), fd: int | None = None) -> dict:
    before = observe()
    require_host(before, baseline, reserve)
    allowance = size + _OVERHEAD
    decision = manager.reserve("native-case", allowance, kind=ReservationKind.TRANSIENT)
    report = {"mode": mode, "requested_bytes": size, "status": "blocked",
              "reason": decision.reason, "host_before": before, "host_after": None,
              "native": None, "minimum_available_bytes": before["available_memory_bytes"],
              "maximum_swap_bytes": before["swap_used_bytes"], "sampled_child_peak_bytes": None}
    if decision.decision is not AdmissionDecision.ADMIT:
        return report
    try:
        with tempfile.TemporaryDirectory(prefix="korgis-native-calibration-") as scratch:
            with tempfile.TemporaryFile() as output:
                env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": scratch,
                       "TMPDIR": scratch, "LC_ALL": "C"}
                child = subprocess.Popen([str(binary), "metal", mode, *map(str, args)],
                    cwd=scratch, env=env, stdout=output, stderr=subprocess.DEVNULL,
                    pass_fds=(fd,) if fd is not None else ())
                deadline = time.monotonic() + 30
                try:
                    while child.poll() is None:
                        if time.monotonic() >= deadline:
                            raise ValueError("native_case_timeout")
                        now = observe()
                        report["minimum_available_bytes"] = min(report["minimum_available_bytes"], now["available_memory_bytes"])
                        report["maximum_swap_bytes"] = max(report["maximum_swap_bytes"], now["swap_used_bytes"])
                        require_host(now, baseline, reserve)
                        footprint = read_native_process_counters(child.pid)["process_physical_footprint_bytes"]
                        if footprint.source.value != "measured" or type(footprint.value) is not int:
                            if child.poll() is None:
                                raise ValueError("native_child_observation_unavailable")
                        else:
                            report["sampled_child_peak_bytes"] = max(report["sampled_child_peak_bytes"] or 0, footprint.value)
                            if footprint.value > allowance:
                                raise ValueError("native_child_allowance_exceeded")
                        time.sleep(0.1)
                    if child.returncode != 0:
                        raise ValueError("native_calibration_failed")
                    output.seek(0)
                    native = parse_report(output.read(8193).decode(), mode, size)
                    report["native"] = native
                    after = observe()
                    report["host_after"] = after
                    require_host(after, baseline, reserve)
                    report.update(status="observed", reason="diagnostic_only")
                finally:
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=5)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "native_case_unavailable"
    finally:
        manager.release("native-case")
        report["ledger_empty"] = not manager.snapshot()
        if not report["ledger_empty"]:
            report.update(status="blocked", reason="native_ledger_not_empty")
    return report


def suite(root: Path, *, source: str, tree: str, digest: str, payload: bool) -> dict:
    result = {"schema": "korgis-qwen4-native-suite-v1", "status": "blocked", "reason": "not_checked",
              "scope": "shared_host_exploratory", "model_manifest_sha256": None, "cases": [],
              "full_model_preview": None, "load_authorized": False, "inference_exercised": False,
              "physical_upper_bound": None, "resident_discount_applied": False}
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        binary = verify_candidate(root, source, tree, digest, payload=payload)
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        manager = ResourceManager(settings.budget, host_observer=observer)
        observe = lambda: _host(observer)
        baseline = observe()
        reserve = max(2*1024**3, settings.headroom_bytes)
        require_host(baseline, baseline, reserve)
        if payload:
            diagnostic, receipt = inspect_local_bundle(ArtifactVerificationStore(), _MANIFEST)
            result["bundle_diagnostic"] = diagnostic
            if receipt is None or diagnostic["registry_matches_receipt"] is not True:
                raise ValueError("verified_qwen4_bundle_required")
            path = Path(receipt.artifact_path)
            result["model_manifest_sha256"] = receipt.sha256
            description = inventory(path)
            if description["status"] != "described":
                raise ValueError("inventory_unavailable")
            headers = bundle_headers(path)
            paths = gguf_shard_paths(path)
            if not receipt.matches_file():
                raise ValueError("bundle_changed_before_suite")
            # Canonical full-artifact floor: deliberately not a physical bound.
            envelope = resident_memory_envelope({
                "model_path": str(path), "resource_model_weights_bytes": receipt.size_bytes,
                "llama_server_moe_cache_mib": 1024})
            estimate = envelope.accounted_bytes
            decision = manager.preview_reservation(estimate) if estimate is not None else None
            result["full_model_preview"] = {
                "scope": "standalone_partial_floor_not_live_reservation",
                "load_authorized": False, "envelope": envelope.as_dict(),
                **admission_metadata(decision, estimate_bytes=estimate)}
            for kind, index, offset, span, stride in payload_plan(description["inventory"], headers):
                fd = os.open(paths[index], os.O_RDONLY | os.O_NONBLOCK)
                try:
                    _check_stamp(fd, receipt.shards[index])
                    case = run_case(binary, kind, stride*(1 if kind == "static" else 2),
                                    manager=manager, observe=observe, baseline=baseline, reserve=reserve,
                                    args=(fd,offset,span,stride), fd=fd)
                    result["cases"].append(case)
                    _check_stamp(fd, receipt.shards[index])
                finally:
                    os.close(fd)
                if case["status"] != "observed":
                    raise ValueError("native_case_blocked")
            if not receipt.matches_file():
                raise ValueError("bundle_changed_during_suite")
        else:
            for mib in _SIZES:
                case = run_case(binary, str(mib), mib*_MIB, manager=manager,
                                observe=observe, baseline=baseline, reserve=reserve)
                result["cases"].append(case)
                if case["status"] != "observed":
                    raise ValueError("native_case_blocked")
        result.update(status="observed", reason="diagnostic_only")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        result["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "native_suite_unavailable"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-tree", required=True)
    parser.add_argument("--expected-binary-sha256", required=True)
    parser.add_argument("--suite", choices=("synthetic","payload"), required=True)
    args = parser.parse_args()
    result = suite(args.candidate_dir, source=args.expected_source, tree=args.expected_tree,
                   digest=args.expected_binary_sha256, payload=args.suite == "payload")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
