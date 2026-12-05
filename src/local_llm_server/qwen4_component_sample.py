"""Bounded host-only GGUF payload sampling; never serving admission evidence.

Run one component per isolated, reviewed Mac task. Samples are observations
of the diagnostic process and host, not native runtime or Metal bounds.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import stat
import subprocess
import time
from pathlib import Path
from contextlib import ExitStack

from .artifact_verification import ArtifactVerificationStore
from .model_sources import resolve_registry_model
from .registry import load_registry
from .gguf_artifacts import gguf_shard_paths
from .gguf_metadata import bundle_headers
from .qwen4_candidate_fit import _eligible
from .qwen4_candidate_preflight import _MODEL_ID, candidate_identity
from .qwen4_fit_probe import _host
from .qwen4_gguf_inventory import _ROUTED, _TABLE, inventory
from .resource_policy import ResourcePolicySettings
from .resource_manager import AdmissionDecision, ReservationKind, ResourceManager
from .resources_macos import (MacOSResourceObserver, _default_run_command,
                              _parse_page_size, _parse_vm_stat_counters)
from .resources_macos_native import read_native_process_counters

_MIB = 1024**2
_CAP = 8 * _MIB
_CHUNK = _MIB
_COMPONENTS = ("static_sample", "ple_rows", "routed_expert_sample", "static_ramp", "static_ramp_2gib")
_RAMP_STAGES = (8 * _MIB, 32 * _MIB, 128 * _MIB, 256 * _MIB)
_RAMP_CAP = _RAMP_STAGES[-1]
_EXTENDED_STAGES = (*_RAMP_STAGES, 512 * _MIB, 1024 * _MIB, 2048 * _MIB)
_RAMP_COMPONENTS = ("static_ramp", "static_ramp_2gib")
_COUNTERS = ("process_physical_footprint_bytes", "process_counter_epoch",
             "process_pageins", "process_disk_read_bytes")


def select_range(component: str, data: dict, headers) -> tuple[int, int, int]:
    """One deterministic contiguous range; never claim all-layer coverage."""
    if component == "ple_rows":
        row = data["ple_row_layout"]
        stride = row["row_stride_bytes"]
        if type(stride) is not int or not 0 < stride <= _CAP:
            raise ValueError("ple_row_exceeds_sample_cap")
        count = min(8, row["row_count"], _CAP // stride)
        result = row["shard_index"], row["file_offset_bytes"], count * stride
    elif component == "routed_expert_sample":
        layer = data["streaming_layout"]["layers"][0]
        if layer["layout"] not in ("separate", "fused"):
            raise ValueError("unsupported_expert_layout")
        row = layer["ranges"]["down"]
        result = row["shard_index"], row["file_offset_bytes"], min(_CAP, row["expert_stride_bytes"])
    elif component == "static_sample":
        candidates = [(t.nbytes, i, t.file_offset) for i, h in enumerate(headers)
                      for t in h.tensors if t.name != _TABLE and not _ROUTED.fullmatch(t.name)]
        if not candidates:
            raise ValueError("static_tensor_unavailable")
        size, index, offset = max(candidates)
        result = index, offset, min(_CAP, size)
    else:
        raise ValueError("unsupported_component")
    index, offset, size = result
    if not (0 <= index < len(headers) and offset >= 0 and 0 < size <= _CAP
            and offset + size <= headers[index].file_bytes):
        raise ValueError("invalid_sample_range")
    return result


def _check_stamp(fd: int, stamp) -> None:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or (
        info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino, info.st_dev
    ) != (stamp.size_bytes, stamp.mtime_ns, stamp.ctime_ns, stamp.inode, stamp.device):
        raise ValueError("sample_shard_changed")


def _sample(observer) -> dict:
    host = _host(observer)
    counters = read_native_process_counters(os.getpid())
    if any(counters[k].source.value != "measured" for k in _COUNTERS):
        raise ValueError("process_counters_unavailable")
    values = {k: counters[k].value for k in _COUNTERS}
    if any(type(v) is not int or v < 0 for v in values.values()):
        raise ValueError("invalid_process_counters")
    return {"host": host, "process": values}


def _guard(sample: dict, initial: dict, reserve: int) -> None:
    host = sample["host"]
    if not _eligible(host) or host["available_memory_bytes"] < reserve + _CAP:
        raise ValueError("sample_host_headroom_unavailable")
    if host["swap_used_bytes"] > initial["host"]["swap_used_bytes"] + 128 * _MIB:
        raise ValueError("sample_swap_growth")
    process = sample["process"]
    before = initial["process"]
    if process["process_counter_epoch"] != before["process_counter_epoch"]:
        raise ValueError("sample_process_identity_changed")
    if any(process[k] < before[k] for k in ("process_pageins", "process_disk_read_bytes")):
        raise ValueError("sample_counter_regression")


def read_sample(fd: int, offset: int, size: int, *, observe, reserve: int) -> dict:
    """Hold only the bounded read buffers; release them even on refusal."""
    if type(offset) is not int or type(size) is not int or offset < 0 or not 0 < size <= _CAP:
        raise ValueError("invalid_sample_range")
    initial = observe()
    _guard(initial, initial, reserve)
    held = []
    samples = [initial]
    started = time.monotonic()
    try:
        read = 0
        while read < size:
            if time.monotonic() - started > 30:
                raise ValueError("sample_deadline_exceeded")
            _guard(samples[-1], initial, reserve)
            count = min(_CHUNK, size - read)
            chunk = os.pread(fd, count, offset + read)
            if len(chunk) != count:
                raise ValueError("sample_short_read")
            held.append(chunk)
            del chunk
            read += count
            samples.append(observe())
            _guard(samples[-1], initial, reserve)
        elapsed = time.monotonic() - started
        if elapsed > 30:
            raise ValueError("sample_deadline_exceeded")
        at_hold = samples[-1]
    finally:
        held.clear()
    after = observe()
    _guard(after, initial, reserve)
    return {"payload_bytes_read": read, "read_and_observe_seconds": elapsed,
            "before": initial, "while_held": at_hold, "after_release": after,
            "sampled_peak_process_footprint_bytes": max(
                s["process"]["process_physical_footprint_bytes"] for s in (*samples, after)),
            "physical_upper_bound": None}



def _vm_breakdown() -> dict:
    """Disjoint labels are not implied; page categories may overlap."""
    try:
        raw = _default_run_command(("vm_stat",))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("vm_stat_unavailable") from exc
    page_size = _parse_page_size(raw)
    counters = _parse_vm_stat_counters(raw)
    keys = ("Pages free", "Pages inactive", "Pages speculative",
            "Pages purgeable", "File-backed pages", "Pages occupied by compressor",
            "Pages stored in compressor", "Pageouts", "Swapouts")
    if page_size is None:
        raise ValueError("vm_page_size_unavailable")
    return {"page_size_bytes": page_size,
            "page_counts": {key: counters.get(key) for key in keys}}


def _static_ranges(headers, *, cap: int | None = None) -> tuple[tuple[int, int, int], ...]:
    """Collect a capped prefix of actual static tensors, never PLE or experts."""
    ranges = []
    remaining = _RAMP_CAP if cap is None else cap
    for i, header in enumerate(headers):
        for tensor in header.tensors:
            if tensor.name == _TABLE or _ROUTED.fullmatch(tensor.name):
                continue
            count = min(tensor.nbytes, remaining)
            if count <= 0 or tensor.file_offset < 0 or tensor.file_offset + count > header.file_bytes:
                raise ValueError("invalid_static_range")
            ranges.append((i, tensor.file_offset, count))
            remaining -= count
            if remaining == 0:
                return tuple(ranges)
    raise ValueError("insufficient_static_payload_for_ramp")


def read_static_ramp(ranges, descriptors, *, manager, observe, reserve: int,
                     stages: tuple[int, ...] | None = None) -> dict:
    """Accumulate real weight bytes under ordinary incremental admission.

    The private ledger accounts only for this diagnostic. Shared-host samples
    are exploratory, never proof of global reservation safety or runtime bounds.
    No allocation of the full model, backend or GPU is performed here.
    """
    stages = _RAMP_STAGES if stages is None else stages
    if (not stages or stages != tuple(sorted(set(stages))) or stages[0] <= 0
            or stages[-1] > _EXTENDED_STAGES[-1]
            or not manager.host_protection_enabled
            or sum(n for _, _, n in ranges) != stages[-1]):
        raise ValueError("invalid_ramp_scope")
    initial = observe()
    report = {"before": initial, "stages": [], "after_release": None,
              "payload_bytes_read": 0, "physical_upper_bound": None,
              "stop_reason": "completed", "admission_refusal": None,
              "ledger_empty": False, "sampled_peak_process_footprint_bytes":
              initial["process"]["process_physical_footprint_bytes"],
              "minimum_observed_available_bytes": initial["host"]["available_memory_bytes"],
              "maximum_observed_swap_bytes": initial["host"]["swap_used_bytes"]}
    held = []
    reservations = []
    started = time.monotonic()
    index, used = 0, 0
    try:
        _guard(initial, initial, reserve)
        for target in stages:
            before = observe()
            _guard(before, initial, reserve)
            delta = target - report["payload_bytes_read"]
            # Reserve an additional 8 MiB for bounded Python read overhead;
            # ordinary manager applies its own host growth factor and reserve.
            key = "static-ramp-" + str(target)
            decision = manager.reserve(key, delta + _CAP, kind=ReservationKind.TRANSIENT)
            if decision.decision is not AdmissionDecision.ADMIT:
                report.update(stop_reason="admission_refused", admission_refusal=decision.reason)
                break
            reservations.append(key)
            while report["payload_bytes_read"] < target:
                if time.monotonic() - started > 60:
                    raise ValueError("ramp_deadline_exceeded")
                shard, offset, length = ranges[index]
                count = min(_CAP, target - report["payload_bytes_read"], length - used)
                if count <= 0:
                    raise ValueError("invalid_ramp_cursor")
                chunk = os.pread(descriptors[shard], count, offset + used)
                if len(chunk) != count:
                    raise ValueError("sample_short_read")
                held.append(chunk)
                del chunk
                used += count
                report["payload_bytes_read"] += count
                if used == length:
                    index, used = index + 1, 0
                sample = observe()
                report["sampled_peak_process_footprint_bytes"] = max(
                    report["sampled_peak_process_footprint_bytes"], sample["process"]["process_physical_footprint_bytes"])
                report["minimum_observed_available_bytes"] = min(
                    report["minimum_observed_available_bytes"], sample["host"]["available_memory_bytes"])
                report["maximum_observed_swap_bytes"] = max(
                    report["maximum_observed_swap_bytes"], sample["host"]["swap_used_bytes"])
                _guard(sample, initial, reserve)
            decision = manager.commit(key)
            report["stages"].append({"held_payload_bytes": target, "before": before,
                                     "after": sample, "commit_decision": decision.decision.value})
            if decision.decision is not AdmissionDecision.ADMIT:
                report.update(stop_reason="commit_refused", admission_refusal=decision.reason)
                break
    except (ValueError, OSError, MemoryError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "ramp_io_or_memory_failure"
        report["stop_reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "ramp_failed"
    finally:
        held.clear()
        for key in reversed(reservations):
            manager.release(key)
        report["ledger_empty"] = not manager.snapshot()
        try:
            after = observe()
            report["after_release"] = after
            _guard(after, initial, reserve)
        except (ValueError, OSError, MemoryError):
            if report["stop_reason"] == "completed":
                report["stop_reason"] = "post_release_observation_failed"
        if not report["ledger_empty"]:
            report["stop_reason"] = "reservation_cleanup_failed"
    return report


def inspect_local_bundle(store, expected_manifest: str) -> tuple[dict, object | None]:
    """Path-free local resolution and receipt diagnosis; never download or rehash."""
    receipt = store.load(_MODEL_ID)
    diagnostic = {
        "expected_manifest_sha256": expected_manifest,
        "receipt_manifest_sha256": receipt.sha256 if receipt else None,
        "receipt_shard_count": len(receipt.shards) if receipt else None,
        "receipt_stamp_valid": None,
        "receipt_shards_present": None,
        "registry_bundle_present": None,
        "registry_matches_receipt": None,
        "registry_shard_sizes_bytes": None,
        "receipt_directory_override": bool(os.getenv("LOCAL_LLM_ARTIFACT_VERIFICATION_DIR")),
        "registry_override": bool(os.getenv("LOCAL_LLM_REGISTRY_PATHS")),
        "reason": "not_checked",
    }
    # Canonical registry resolution is local-only, use the exact quantization alias.
    registry_path = None
    try:
        registry = load_registry()
        entry = registry["models"].get("qwen4-35b-a3b-ud-q4km")
        if isinstance(entry, dict) and entry.get("model_id") == _MODEL_ID:
            resolved = resolve_registry_model("qwen4-35b-a3b-ud-q4km", entry,
                                              registry["models_dir"])
            if resolved.downloaded and resolved.local_path:
                parts = gguf_shard_paths(resolved.local_path)
                diagnostic["registry_bundle_present"] = len(parts) == 2
                if len(parts) == 2:
                    registry_path = parts[0]
                    diagnostic["registry_shard_sizes_bytes"] = [p.stat().st_size for p in parts]
            else:
                diagnostic["registry_bundle_present"] = False
    except (ValueError, OSError, KeyError, TypeError):
        diagnostic["registry_bundle_present"] = False
    if receipt is None:
        diagnostic["reason"] = "verified_qwen4_bundle_required"
        return diagnostic, None
    path = Path(receipt.artifact_path)
    try:
        diagnostic["receipt_shards_present"] = len(gguf_shard_paths(path)) == 2
    except (OSError, ValueError):
        diagnostic["receipt_shards_present"] = False
    diagnostic["receipt_stamp_valid"] = receipt.matches_file(path)
    if registry_path is not None:
        diagnostic["registry_matches_receipt"] = registry_path == path
    if len(receipt.shards) != 2:
        reason = "receipt_not_two_shard_bundle"
    elif not diagnostic["receipt_shards_present"]:
        reason = "receipt_shard_missing"
    elif not diagnostic["receipt_stamp_valid"]:
        reason = "receipt_stamp_stale"
    elif receipt.sha256 != expected_manifest:
        reason = "receipt_manifest_differs_from_expected"
    elif diagnostic["registry_matches_receipt"] is False:
        reason = "registry_receipt_path_disagreement"
    else:
        diagnostic["reason"] = "verified"
        return diagnostic, receipt
    diagnostic["reason"] = reason
    return diagnostic, None


def probe(candidate_dir: Path, *, expected_source: str, expected_tree: str,
          expected_manifest: str, component: str) -> dict:
    report = {"schema": "korgis-qwen4-host-component-sample-v1", "status": "blocked",
              "reason": "not_checked", "component": component if component in _COMPONENTS else None,
              "identity": None, "model_manifest_sha256": None, "observation": None,
              "bundle_diagnostic": None,
              "scope": "bounded_host_payload_sample_not_runtime",
              "payload_cap_bytes": (_EXTENDED_STAGES[-1] if component == "static_ramp_2gib"
                                    else _RAMP_CAP if component == "static_ramp" else _CAP),
              "load_authorized": False, "resident_discount_applied": False,
              "inference_exercised": False, "device_memory_safety_claim": False,
              "metal_allocation_exercised": False}
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        if component not in _COMPONENTS or not re.fullmatch(r"[0-9a-f]{64}", expected_manifest):
            raise ValueError("invalid_sample_request")
        report["identity"] = candidate_identity(candidate_dir, expected_source, expected_tree=expected_tree)
        diagnostic, receipt = inspect_local_bundle(ArtifactVerificationStore(), expected_manifest)
        report["bundle_diagnostic"] = diagnostic
        if receipt is None:
            raise ValueError(diagnostic["reason"])
        path = Path(receipt.artifact_path)
        report["model_manifest_sha256"] = receipt.sha256
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        reserve = max(2 * 1024**3, settings.headroom_bytes)
        observer = MacOSResourceObserver()
        initial = _sample(observer)
        _guard(initial, initial, reserve)
        description = inventory(path)
        if description["status"] != "described":
            raise ValueError("verified_inventory_unavailable")
        headers = bundle_headers(path)
        if not receipt.matches_file(path):
            raise ValueError("bundle_changed_before_sample")
        paths = gguf_shard_paths(path)

        def observe():
            sample = _sample(observer)
            _guard(sample, initial, reserve)
            return sample

        if component in _RAMP_COMPONENTS:
            stages = _EXTENDED_STAGES if component == "static_ramp_2gib" else _RAMP_STAGES
            ranges = _static_ranges(headers, cap=stages[-1])
            manager = ResourceManager(settings.budget, host_observer=observer)

            def observe_ramp():
                return observe() | {"vm_stat": _vm_breakdown()}

            descriptors = {}
            with ExitStack() as stack:
                for index in sorted({i for i, _, _ in ranges}):
                    fd = os.open(paths[index], os.O_RDONLY | os.O_NONBLOCK)
                    stack.callback(os.close, fd)
                    _check_stamp(fd, receipt.shards[index])
                    descriptors[index] = fd
                observation = read_static_ramp(ranges, descriptors, manager=manager,
                                               observe=observe_ramp, reserve=reserve, stages=stages)
                for index, fd in descriptors.items():
                    _check_stamp(fd, receipt.shards[index])
        else:
            index, offset, size = select_range(component, description["inventory"], headers)
            fd = os.open(paths[index], os.O_RDONLY | os.O_NONBLOCK)
            try:
                _check_stamp(fd, receipt.shards[index])
                observation = read_sample(fd, offset, size, observe=observe, reserve=reserve)
                _check_stamp(fd, receipt.shards[index])
            finally:
                os.close(fd)
        if not receipt.matches_file(path):
            raise ValueError("bundle_changed_during_sample")
        if component in _RAMP_COMPONENTS and observation["stop_reason"] != "completed":
            report.update(reason=observation["stop_reason"], observation=observation)
        else:
            report.update(status="observed", reason="diagnostic_only", observation=observation)
    except ValueError as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "invalid_sample"
    except (OSError, KeyError, TypeError, AttributeError, IndexError, MemoryError):
        report["reason"] = "component_sample_unavailable"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-tree", required=True)
    parser.add_argument("--expected-manifest", required=True)
    parser.add_argument("--component", choices=_COMPONENTS, required=True)
    args = parser.parse_args(argv)
    report = probe(args.candidate_dir, expected_source=args.expected_source,
                   expected_tree=args.expected_tree, expected_manifest=args.expected_manifest,
                   component=args.component)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
