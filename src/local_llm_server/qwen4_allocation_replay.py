"""Supervised co-resident native allocation rehearsal; never serving admission evidence."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import selectors
import subprocess
import tempfile
import time
from pathlib import Path

from .artifact_identity import sha256_file
from .artifact_verification import ArtifactVerificationStore
from .qwen4_component_sample import inspect_local_bundle, _vm_breakdown
from .qwen4_native_qualification import require_host, _MANIFEST, _UPSTREAM
from .resource_manager import AdmissionDecision, ReservationKind, ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources import ResourcePressure, ResourceValueSource, classify_memory_pressure
from .resources_macos import MacOSResourceObserver
from .resources_macos_native import read_native_process_counters

ACTIVE_HTTP_ELEVATED_FRACTION = 0.10

_MIB = 1024**2
_METADATA_ALLOWANCE = 768*_MIB
_CHUNK = 256*_MIB
_TOTAL = 5*1024*_MIB
_PADDING = 65536
_ROLES = {"model", "kv_recurrent", "cache_staging", "compute"}
_BIN = "korgis-qwen4-allocation-replay"


# Owner-approved, isolated diagnostic only. Never selected by serving composition.
_WARNING_FLOOR = 4*1024**3
_WARNING_PAGING_CAP = 128*_MIB
_SETTLE_SAMPLES = 6
_SETTLE_COMPRESSOR_GROWTH = 64*_MIB
_SETTLE_AVAILABLE_LOSS = 128*_MIB
_SETTLE_PAGING_GROWTH = _MIB
_WARNING_COUNTERS = ("pageouts_bytes", "swapouts_bytes")
_WARNING_FIELDS = ("available_memory_bytes", "total_memory_bytes", "swap_used_bytes",
                   "compressor_physical_bytes", "compressor_logical_bytes", *_WARNING_COUNTERS)


class _WarningReplayManager(ResourceManager):
    """Reuse the canonical ledger, pending growth factor and commit/rollback.

    Only the explicitly selected diagnostic pressure/floor differs. Production
    construction never selects this class; no resident discount or load.
    """
    def _host_pressure_and_reserve(self, snapshot):
        derived = self._effective_pressure(classify_memory_pressure(snapshot))
        native = snapshot.native_memory.pressure_level
        if (snapshot.platform != "darwin" or native.source is not ResourceValueSource.MEASURED
                or type(native.value) is not int or native.value not in (1, 2)
                or derived not in (ResourcePressure.NORMAL, ResourcePressure.ELEVATED)):
            return ResourcePressure.CRITICAL, _WARNING_FLOOR
        # The warning is an explicit experimental condition, not "normal"
        # system health. This return is only the private ledger's gate input.
        return ResourcePressure.NORMAL, max(_WARNING_FLOOR, self.budget.headroom_bytes)

    _stage_cap = _METADATA_ALLOWANCE

    def reserve(self, reservation_id, requested_bytes, *, kind=ReservationKind.RESIDENT):
        if kind is not ReservationKind.TRANSIENT:
            raise ValueError("warning_replay_transient_only")
        if not 0 <= requested_bytes <= self._stage_cap:
            raise ValueError("warning_replay_stage_cap")
        with self._lock:
            if sum(r.accounted_bytes for r in self.snapshot()) + requested_bytes > _TOTAL+_METADATA_ALLOWANCE+64*_MIB:
                raise ValueError("warning_replay_total_cap")
            return super().reserve(reservation_id, requested_bytes, kind=kind)


def require_warning_host(current: dict, baseline: dict, previous: dict, reserve: int) -> None:
    if (current.get("native_pressure_source") != "measured"
            or current.get("available_memory_source") != "measured"
            or current.get("swap_source") != "measured"
            or any(type(current.get(k)) is not int or current[k] < 0 for k in _WARNING_FIELDS)
            or current["total_memory_bytes"] != baseline["total_memory_bytes"]
            or not 0 < current["total_memory_bytes"]
            or current["available_memory_bytes"] > current["total_memory_bytes"]):
        raise ValueError("warning_replay_observation_unavailable")
    if current["native_pressure_level"] == 4 or current["derived_pressure"] == "critical":
        raise ValueError("warning_replay_critical_pressure")
    if current["native_pressure_level"] not in (1, 2) or current["derived_pressure"] not in ("normal", "elevated"):
        raise ValueError("warning_replay_pressure_unavailable")
    if current["available_memory_bytes"] < max(_WARNING_FLOOR, reserve):
        raise ValueError("warning_replay_headroom_floor")
    if any(current[k] < previous[k] for k in _WARNING_COUNTERS):
        raise ValueError("warning_replay_counter_reset")
    if (current["swap_used_bytes"] > baseline["swap_used_bytes"]+_WARNING_PAGING_CAP
            or any(current[k] > baseline[k]+_WARNING_PAGING_CAP for k in _WARNING_COUNTERS)):
        raise ValueError("warning_replay_paging_growth")


def settle_warning_stage(observe, *, sleep=time.sleep) -> dict:
    """Hold allocations; require a stable three-sample tail within six samples.

    observe() continues to enforce hard guards and the child footprint limit.
    Compression is an observed recovery mechanism, not additional capacity.
    """
    samples = []
    for index in range(_SETTLE_SAMPLES):
        if index:
            sleep(1)
        samples.append(observe())
        if len(samples) < 3:
            continue
        tail = samples[-3:]
        first = tail[0]
        compressor_growth = max(r["compressor_physical_bytes"] for r in tail)-first["compressor_physical_bytes"]
        available_loss = first["available_memory_bytes"]-min(r["available_memory_bytes"] for r in tail)
        paging_growth = max(tail[-1][k]-first[k] for k in _WARNING_COUNTERS)
        swap_growth = max(r["swap_used_bytes"] for r in tail)-first["swap_used_bytes"]
        if (compressor_growth <= _SETTLE_COMPRESSOR_GROWTH
                and available_loss <= _SETTLE_AVAILABLE_LOSS
                and paging_growth <= _SETTLE_PAGING_GROWTH
                and swap_growth <= _SETTLE_PAGING_GROWTH):
            return {"stable": True, "samples": samples}
    return {"stable": False, "samples": samples}


def warning_preflight(window: dict, reserve: int) -> dict:
    """Bounded diagnostic preflight: accept quiet tails, not zero lifetime paging."""
    result = {"scope": "warning_replay_only", "eligible": False, "reason": "invalid_window"}
    rows = window.get("samples", [])
    if not 3 <= len(rows) <= _SETTLE_SAMPLES:
        return result
    times = [r["captured_at_monotonic"] for r in rows]
    if any(not 0 < b-a <= 10 for a,b in zip(times,times[1:])) or times[-1]-times[0] > 30:
        return result
    samples = [r | {"available_memory_bytes": r["available_bytes"],
                    "total_memory_bytes": r["total_bytes"],
                    "available_memory_source": "measured",
                    "swap_source": "measured", "native_pressure_source": "measured"}
               for r in rows]
    baseline = previous = samples[0]
    try:
        for current in samples:
            require_warning_host(current, baseline, previous, reserve)
            previous = current
        # A small transient pageout is not evidence of unsafe load. Keep the
        # preflight budget much narrower than the active trial's cumulative cap.
        # Never erase earlier growth by extending the observation window.
        paging = max(samples[-1][k]-baseline[k] for k in _WARNING_COUNTERS)
        swap = max(r["swap_used_bytes"] for r in samples)-baseline["swap_used_bytes"]
        result["paging_growth_bytes"] = paging
        result["swap_growth_bytes"] = swap
        if paging > 4*_MIB or swap > _MIB:
            raise ValueError("warning_replay_preexisting_paging")
        if baseline["available_memory_bytes"]-min(r["available_memory_bytes"] for r in samples) > 512*_MIB:
            raise ValueError("warning_replay_unstable_baseline")
        if max(r["compressor_physical_bytes"] for r in samples)-baseline["compressor_physical_bytes"] > 128*_MIB:
            raise ValueError("warning_replay_unstable_baseline_compression")
        tail = samples[-3:]
        first = tail[0]
        # At most 1 MiB per counter over the last two intervals, and no
        # consecutive growth in either counter or swap across both intervals.
        # This separates small bursts from continuous paging, even at low rates.
        persistent = any(all(b[k] > a[k] for a,b in zip(tail,tail[1:]))
                         for k in (*_WARNING_COUNTERS, "swap_used_bytes"))
        if (persistent or any(tail[-1][k]-first[k] > _SETTLE_PAGING_GROWTH for k in _WARNING_COUNTERS)
                or max(r["swap_used_bytes"] for r in tail)-first["swap_used_bytes"] > _SETTLE_PAGING_GROWTH):
            raise ValueError("warning_replay_paging_not_settled")
        if (first["available_memory_bytes"]-min(r["available_memory_bytes"] for r in tail) > _SETTLE_AVAILABLE_LOSS
                or max(r["compressor_physical_bytes"] for r in tail)-first["compressor_physical_bytes"] > _SETTLE_COMPRESSOR_GROWTH):
            raise ValueError("warning_replay_baseline_not_settled")
        result.update(eligible=True, reason="bounded_warning_trial_eligible")
    except (ValueError, KeyError, TypeError) as exc:
        result["reason"] = str(exc) if re.fullmatch(r"[a-z0-9_]+", str(exc)) else "invalid_window"
    return result


def verify_artifact(root: Path, source: str, tree: str, digest: str) -> Path:
    path, receipt = root / _BIN, root / "identity.json"
    if (path.is_symlink() or receipt.is_symlink() or not path.is_file()
            or receipt.stat().st_size > 8192
            or any(not re.fullmatch(r"[a-f0-9]{40}", x) for x in (source, tree))
            or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError("invalid_replay_artifact")
    expected = {"schema": "korgis-qwen4-allocation-replay-artifact-v1",
                "korgis_checkout_commit": source, "korgis_checkout_tree": tree,
                "upstream_commit": _UPSTREAM, "binary_sha256": digest,
                "model_loaded": False, "inference_exercised": False, "load_authorized": False}
    if json.loads(receipt.read_text()) != expected or sha256_file(path) != digest:
        raise ValueError("replay_artifact_identity_mismatch")
    return path.resolve()


def plan_steps(plan: dict) -> list[tuple[str, bool, int]]:
    if (set(plan) != {"event", "total_bytes", "fixture", "rows"} or plan["event"] != "plan"
            or plan["fixture"] is not False or type(plan["total_bytes"]) is not int
            or not 0 < plan["total_bytes"] <= _TOTAL
            or not isinstance(plan["rows"], list) or not 1 <= len(plan["rows"]) <= 64):
        raise ValueError("invalid_replay_plan")
    steps = []
    total = 0
    roles = set()
    for row in plan["rows"]:
        if (not isinstance(row, dict) or set(row) != {"component", "bytes", "host_buffer"}
                or row["component"] not in _ROLES or type(row["host_buffer"]) is not bool
                or type(row["bytes"]) is not int or not 0 < row["bytes"] <= _TOTAL-total):
            raise ValueError("invalid_replay_row")
        remaining = row["bytes"]
        total += remaining
        roles.add(row["component"])
        while remaining:
            size = min(_CHUNK, remaining)
            steps.append((row["component"], row["host_buffer"], size))
            remaining -= size
    if roles != _ROLES or total != plan["total_bytes"]:
        raise ValueError("incomplete_replay_plan")
    return steps


def validate_phase(event: dict, phase: str, sequence: int, lower: int, upper: int,
                   allowance: int) -> int:
    if (set(event) != {"event", "id", "held_bytes", "footprint_bytes"}
            or event["event"] != phase or type(event["id"]) is not int or event["id"] != sequence
            or type(event["held_bytes"]) is not int or not lower <= event["held_bytes"] <= upper
            or type(event["footprint_bytes"]) is not int
            or not 0 < event["footprint_bytes"] <= allowance):
        raise ValueError("replay_phase_invalid_or_allowance_exceeded")
    return event["held_bytes"]


class Channel:
    """Bounded line protocol; the observer is called while the child is working."""
    def __init__(self, child, observe):
        self.child = child
        self.observe = observe
        self.buffer = bytearray()

    def send(self, command: str) -> None:
        self.child.stdin.write((command+"\n").encode())
        self.child.stdin.flush()

    def receive(self, *, finished=None, timeout: float = 30) -> dict | None:
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.child.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                self.observe()
                if finished is not None and finished():
                    # Check the pipe first so a pending native request is
                    # never discarded merely because the HTTP call finished.
                    if not self.buffer and not selector.select(0):
                        return None
                if time.monotonic() >= deadline:
                    raise ValueError("replay_stage_timeout")
                if not selector.select(0.1):
                    continue
                chunk = os.read(self.child.stdout.fileno(), 4096)
                if not chunk:
                    raise ValueError("replay_unexpected_eof")
                self.buffer.extend(chunk)
                if len(self.buffer) > 32768:
                    raise ValueError("replay_output_cap")
        line, _, self.buffer = self.buffer.partition(b"\n")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("replay_protocol_invalid")
        self.observe()
        return value


def run_protocol(channel, manager, *, report: dict, observe, permit, settle=None) -> None:
    def stabilize(stage):
        if settle is not None:
            result = settle(observe)
            report.setdefault("stabilization", []).append({"stage": stage, **result})
            if not result["stable"]:
                raise ValueError("warning_replay_stage_not_stable")

    plan = channel.receive()
    steps = plan_steps(plan)
    report["plan"] = plan
    decision = manager.commit("metadata")
    if decision.decision is not AdmissionDecision.ADMIT:
        report["admission_refusal"] = decision.reason
        raise ValueError("metadata_commit_refused")
    stabilize("metadata")
    channel.send("begin")
    held = 0
    allowance = _METADATA_ALLOWANCE
    for sequence, (role, host, size) in enumerate(steps, 1):
        request = channel.receive()
        if request != {"event": "request", "id": sequence, "bytes": size}:
            raise ValueError("replay_request_mismatch")
        key = "buffer-"+str(sequence)
        decision = manager.reserve(key, size+_PADDING, kind=ReservationKind.TRANSIENT)
        if decision.decision is not AdmissionDecision.ADMIT:
            report["admission_refusal"] = decision.reason
            raise ValueError("buffer_reservation_refused")
        allowance += size+_PADDING
        permit(allowance)
        channel.send("admit "+str(sequence))
        event = channel.receive()
        held = validate_phase(event, "allocated", sequence, held+size,
                              held+size+_PADDING, allowance)
        report["stages"].append({"id": sequence, "component": role, "host_buffer": host,
                                 "requested_bytes": size, "native": event, "host": observe()})
        decision = manager.commit(key)
        if decision.decision is not AdmissionDecision.ADMIT:
            report["admission_refusal"] = decision.reason
            raise ValueError("buffer_commit_refused")
        stabilize(sequence)
    final = channel.receive()
    validate_phase(final, "held", len(steps), held, held, allowance)
    report["held"] = final
    # Observe all buffers while they are co-resident, not after the child exits.
    for _ in range(3):
        time.sleep(0.1)
        observe()
    channel.send("release")
    released = channel.receive()
    validate_phase(released, "released", len(steps), 0, 0, allowance)
    report["released"] = released


def sample_host(observer) -> dict:
    snapshot = observer.snapshot()
    native = snapshot.native_memory.pressure_level
    # Keep one coherent snapshot for both native and derived observations.
    return {"available_memory_bytes": snapshot.available_memory_bytes.value,
            "available_memory_source": snapshot.available_memory_bytes.source.value,
            "total_memory_bytes": snapshot.total_memory_bytes.value,
            "swap_used_bytes": snapshot.swap_used_bytes.value,
            "swap_source": snapshot.swap_used_bytes.source.value,
            "derived_pressure": classify_memory_pressure(snapshot).value,
            "native_pressure_level": native.value,
            "native_pressure_source": native.source.value,
            "compressor_physical_bytes": snapshot.native_memory.compressor_physical_bytes.value,
            "compressor_logical_bytes": snapshot.native_memory.compressor_logical_bytes.value,
            "pageouts_bytes": snapshot.native_memory.pageouts_bytes.value,
            "swapouts_bytes": snapshot.native_memory.swapouts_bytes.value}


def record_guard_sample(report: dict, current: dict, baseline: dict, reserve: int, *,
                        warning_trial: bool = False, previous: dict | None = None,
                        active_http: bool = False) -> None:
    """Record the triggering sample *before* the guard raises; do not overwrite it."""
    for field, summary, reducer in (
            ("available_memory_bytes", "minimum_available_bytes", min),
            ("swap_used_bytes", "maximum_swap_bytes", max)):
        if type(current[field]) is int:
            old = report.get(summary)
            report[summary] = reducer(old, current[field]) if type(old) is int else current[field]
    try:
        if warning_trial:
            require_warning_host(current, baseline, previous or baseline, reserve)
        else:
            guard_sample = current
            if active_http and current["derived_pressure"] == "elevated":
                total = current["total_memory_bytes"]
                available = current["available_memory_bytes"]
                if (type(total) is int and type(available) is int and
                        0 <= available <= total and
                        available > total * ACTIVE_HTTP_ELEVATED_FRACTION):
                    guard_sample = current | {"derived_pressure": "normal"}
            require_host(guard_sample, baseline, reserve)
            if current["native_pressure_level"] in (2, 4):
                raise ValueError("native_kernel_pressure_elevated")
            if current["native_pressure_level"] != 1 or current["native_pressure_source"] != "measured":
                raise ValueError("native_kernel_pressure_unavailable")
    except ValueError:
        if report["first_guard_failure"] is None:
            report["first_guard_failure"] = current.copy()
        raise


def optional_vm_breakdown() -> dict | None:
    try:
        return _vm_breakdown()
    except (OSError, ValueError):
        return None


def execute(binary: Path, path: Path, *, observer, manager, reserve: int,
            warning_trial: bool = False, protocol=run_protocol,
            command_builder=None, stabilize_normal=False, total_timeout: float = 180,
            cancelled=None, http_ready=None) -> dict:
    baseline = sample_host(observer)
    previous = baseline
    report = {"status": "blocked", "reason": "not_checked", "baseline": baseline,
              "after": None, "minimum_available_bytes": baseline["available_memory_bytes"],
              "maximum_swap_bytes": baseline["swap_used_bytes"], "sampled_peak_bytes": None,
              "admission_refusal": None, "plan": None, "stages": [], "held": None,
              "released": None, "ledger_empty": False, "native_exit_code": None,
              "first_guard_failure": None, "vm_before": optional_vm_breakdown(),
              "vm_at_stop": None, "vm_after": None}
    child = None
    allowance = _METADATA_ALLOWANCE
    started = time.monotonic()

    def permit(value):
        nonlocal allowance
        allowance = value

    def observe():
        nonlocal previous
        if cancelled is not None and cancelled():
            raise ValueError("replay_cancelled_before_ready")
        current = sample_host(observer)
        try:
            record_guard_sample(
                report, current, baseline, reserve, warning_trial=warning_trial, previous=previous,
                active_http=http_ready is not None and http_ready(),
            )
            previous = current
        except ValueError:
            if report["vm_at_stop"] is None:
                report["vm_at_stop"] = optional_vm_breakdown()
            raise
        if time.monotonic()-started > total_timeout:
            raise ValueError("replay_total_timeout")
        if child is not None and child.poll() is None:
            value = read_native_process_counters(child.pid)["process_physical_footprint_bytes"]
            if value.source.value != "measured" or type(value.value) is not int:
                if child.poll() is None:
                    raise ValueError("replay_footprint_unavailable")
            else:
                report["sampled_peak_bytes"] = max(report["sampled_peak_bytes"] or 0, value.value)
                if value.value > allowance:
                    raise ValueError("replay_footprint_allowance_exceeded")
        return current

    try:
        if cancelled is not None and cancelled():
            raise ValueError("replay_cancelled_before_ready")
        record_guard_sample(report, baseline, baseline, reserve, warning_trial=warning_trial)
        decision = manager.reserve("metadata", _METADATA_ALLOWANCE, kind=ReservationKind.TRANSIENT)
        if decision.decision is not AdmissionDecision.ADMIT:
            report["admission_refusal"] = decision.reason
            raise ValueError("metadata_reservation_refused")
        with tempfile.TemporaryDirectory(prefix="korgis-qwen4-replay-") as scratch:
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": scratch,
                   "TMPDIR": scratch, "LC_ALL": "C"}
            command = [str(binary), str(path)]
            if command_builder is not None:
                command = command_builder(binary, path, scratch, env)
            with subprocess.Popen(command, cwd=scratch, env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    bufsize=0, start_new_session=True) as child:
                channel = Channel(child, observe)
                try:
                    protocol(channel, manager, report=report, observe=observe, permit=permit,
                                 settle=settle_warning_stage if warning_trial or stabilize_normal else None)
                    if child.wait(timeout=5) != 0:
                        raise ValueError("replay_child_failed")
                    report["status"] = "observed"
                    report["reason"] = "diagnostic_only"
                finally:
                    if child.poll() is None:
                        try:
                            channel.send("stop")
                            child.wait(timeout=2)
                        except (OSError, subprocess.TimeoutExpired):
                            child.terminate()
                            try:
                                child.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait(timeout=5)
                    report["native_exit_code"] = child.poll()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "replay_unavailable"
    finally:
        for entry in manager.snapshot():
            manager.release(entry.reservation_id)
        report["ledger_empty"] = not manager.snapshot()
        try:
            report["after"] = sample_host(observer)
            report["vm_after"] = optional_vm_breakdown()
            record_guard_sample(report, report["after"], baseline, reserve, warning_trial=warning_trial, previous=previous)
        except (OSError, ValueError, TypeError, KeyError):
            if report["status"] == "observed":
                report.update(status="blocked", reason="replay_post_release_observation_failed")
        if not report["ledger_empty"]:
            report.update(status="blocked", reason="replay_ledger_not_empty")
    return report


def preflight_window(observer, manager, *, sleep=time.sleep, warning_reserve=None) -> dict:
    """Host-only observations; no allocation or reservation.

    Normal mode retains exactly three samples. A warning trial may extend
    the same baseline by up to three observations to wait out a small burst.
    Hard refusals never trigger another observation window.
    """
    samples = [observer.snapshot()]
    for _ in range(2):
        sleep(1)
        samples.append(observer.snapshot())
    while True:
        window = manager.preview_memory_window(samples, candidate_bytes=(64*_MIB, 128*_MIB, _CHUNK))
        if warning_reserve is None or len(samples) >= _SETTLE_SAMPLES:
            return window
        decision = warning_preflight(window, warning_reserve)
        if decision["reason"] not in ("warning_replay_paging_not_settled", "warning_replay_baseline_not_settled"):
            return window
        sleep(1)
        samples.append(observer.snapshot())


def probe(root: Path, *, source: str, tree: str, digest: str, warning_trial: bool = False) -> dict:
    result = {"schema": "korgis-qwen4-allocation-replay-v1", "status": "blocked",
              "reason": "not_checked", "scope": "shared_host_exploratory",
              "model_manifest_sha256": None, "model_loaded": False, "inference_exercised": False,
              "load_authorized": False, "resident_discount_applied": False,
              "physical_upper_bound": None, "observation": None, "shadow_preflight": None,
              "warning_trial": warning_trial, "warning_preflight": None,
              "warning_stabilization_enabled": warning_trial}
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        binary = verify_artifact(root, source, tree, digest)
        diagnostic, receipt = inspect_local_bundle(ArtifactVerificationStore(), _MANIFEST)
        result["bundle_diagnostic"] = diagnostic
        if receipt is None or diagnostic["registry_matches_receipt"] is not True:
            raise ValueError("verified_qwen4_bundle_required")
        path = Path(receipt.artifact_path)
        result["model_manifest_sha256"] = receipt.sha256
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        manager = ResourceManager(settings.budget, host_observer=observer)
        reserve = max(2*1024**3, settings.headroom_bytes)
        window = preflight_window(observer, manager,
                                  warning_reserve=max(reserve, _WARNING_FLOOR) if warning_trial else None)
        result["shadow_preflight"] = window
        if warning_trial:
            reserve = max(reserve, _WARNING_FLOOR)
            warning = warning_preflight(window, reserve)
            result["warning_preflight"] = warning
            if not warning["eligible"]:
                raise ValueError("warning_preflight_not_eligible")
            manager = _WarningReplayManager(settings.budget, host_observer=observer)
        else:
            if window["assessment"] != "eligible_for_existing_bounded_probe":
                raise ValueError("shadow_preflight_not_eligible")
            if window["recommended_probe_bytes"] != _CHUNK:
                raise ValueError("shadow_preflight_smaller_chunk_recommended")
        observation = execute(binary, path, observer=observer, manager=manager,
                              reserve=reserve, warning_trial=warning_trial)
        result["observation"] = observation
        if not receipt.matches_file():
            raise ValueError("bundle_changed_during_replay")
        result.update(status=observation["status"], reason=observation["reason"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        result["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "replay_unavailable"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-tree", required=True)
    parser.add_argument("--expected-binary-sha256", required=True)
    parser.add_argument("--warning-trial", action="store_true", help="explicit isolated bounded warning experiment; never serving")
    args = parser.parse_args()
    result = probe(args.candidate_dir, source=args.expected_source,
                   tree=args.expected_tree, digest=args.expected_binary_sha256, warning_trial=args.warning_trial)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
