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
import time
from pathlib import Path

from .artifact_verification import ArtifactVerificationStore
from .gguf_artifacts import gguf_shard_paths
from .gguf_metadata import bundle_headers
from .qwen4_candidate_fit import _eligible
from .qwen4_candidate_preflight import _MODEL_ID, candidate_identity
from .qwen4_fit_probe import _host
from .qwen4_gguf_inventory import _ROUTED, _TABLE, inventory
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver
from .resources_macos_native import read_native_process_counters

_MIB = 1024**2
_CAP = 8 * _MIB
_CHUNK = _MIB
_COMPONENTS = ("static_sample", "ple_rows", "routed_expert_sample")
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


def probe(candidate_dir: Path, *, expected_source: str, expected_tree: str,
          expected_manifest: str, component: str) -> dict:
    report = {"schema": "korgis-qwen4-host-component-sample-v1", "status": "blocked",
              "reason": "not_checked", "component": component if component in _COMPONENTS else None,
              "identity": None, "model_manifest_sha256": None, "observation": None,
              "scope": "bounded_host_payload_sample_not_runtime", "payload_cap_bytes": _CAP,
              "load_authorized": False, "resident_discount_applied": False,
              "inference_exercised": False, "device_memory_safety_claim": False,
              "metal_allocation_exercised": False}
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        if component not in _COMPONENTS or not re.fullmatch(r"[0-9a-f]{64}", expected_manifest):
            raise ValueError("invalid_sample_request")
        report["identity"] = candidate_identity(candidate_dir, expected_source, expected_tree=expected_tree)
        store = ArtifactVerificationStore()
        existing = store.load(_MODEL_ID)
        if existing is None:
            raise ValueError("verified_qwen4_bundle_required")
        path = Path(existing.artifact_path)
        receipt = store.valid_for_file(_MODEL_ID, path)
        if receipt is None or len(receipt.shards) != 2 or receipt.sha256 != expected_manifest:
            raise ValueError("verified_qwen4_manifest_mismatch")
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
        index, offset, size = select_range(component, description["inventory"], headers)
        if not receipt.matches_file(path):
            raise ValueError("bundle_changed_before_sample")
        shard = gguf_shard_paths(path)[index]
        fd = os.open(shard, os.O_RDONLY | os.O_NONBLOCK)
        try:
            _check_stamp(fd, receipt.shards[index])
            def observe():
                sample = _sample(observer)
                _guard(sample, initial, reserve)
                return sample
            observation = read_sample(fd, offset, size, observe=observe, reserve=reserve)
            _check_stamp(fd, receipt.shards[index])
        finally:
            os.close(fd)
        if not receipt.matches_file(path):
            raise ValueError("bundle_changed_during_sample")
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
