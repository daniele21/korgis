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
from .qwen4_component_sample import inspect_local_bundle
from .qwen4_fit_probe import _host
from .qwen4_native_qualification import require_host, _MANIFEST, _UPSTREAM
from .resource_manager import AdmissionDecision, ReservationKind, ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver
from .resources_macos_native import read_native_process_counters

_MIB = 1024**2
_METADATA_ALLOWANCE = 768*_MIB
_CHUNK = 256*_MIB
_TOTAL = 5*1024*_MIB
_PADDING = 65536
_ROLES = {"model", "kv_recurrent", "cache_staging", "compute"}
_BIN = "korgis-qwen4-allocation-replay"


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

    def receive(self) -> dict:
        deadline = time.monotonic() + 30
        with selectors.DefaultSelector() as selector:
            selector.register(self.child.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                self.observe()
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


def run_protocol(channel, manager, *, report: dict, observe, permit) -> None:
    plan = channel.receive()
    steps = plan_steps(plan)
    report["plan"] = plan
    decision = manager.commit("metadata")
    if decision.decision is not AdmissionDecision.ADMIT:
        report["admission_refusal"] = decision.reason
        raise ValueError("metadata_commit_refused")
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


def execute(binary: Path, path: Path, *, observer, manager, reserve: int) -> dict:
    baseline = _host(observer)
    report = {"status": "blocked", "reason": "not_checked", "baseline": baseline,
              "after": None, "minimum_available_bytes": baseline["available_memory_bytes"],
              "maximum_swap_bytes": baseline["swap_used_bytes"], "sampled_peak_bytes": None,
              "admission_refusal": None, "plan": None, "stages": [], "held": None,
              "released": None, "ledger_empty": False}
    child = None
    allowance = _METADATA_ALLOWANCE
    started = time.monotonic()

    def permit(value):
        nonlocal allowance
        allowance = value

    def observe():
        current = _host(observer)
        require_host(current, baseline, reserve)
        report["minimum_available_bytes"] = min(report["minimum_available_bytes"], current["available_memory_bytes"])
        report["maximum_swap_bytes"] = max(report["maximum_swap_bytes"], current["swap_used_bytes"])
        if time.monotonic()-started > 180:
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
        require_host(baseline, baseline, reserve)
        decision = manager.reserve("metadata", _METADATA_ALLOWANCE, kind=ReservationKind.TRANSIENT)
        if decision.decision is not AdmissionDecision.ADMIT:
            report["admission_refusal"] = decision.reason
            raise ValueError("metadata_reservation_refused")
        with tempfile.TemporaryDirectory(prefix="korgis-qwen4-replay-") as scratch:
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": scratch,
                   "TMPDIR": scratch, "LC_ALL": "C"}
            with subprocess.Popen([str(binary), str(path)], cwd=scratch, env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    bufsize=0) as child:
                channel = Channel(child, observe)
                try:
                    run_protocol(channel, manager, report=report, observe=observe, permit=permit)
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
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "replay_unavailable"
    finally:
        for entry in manager.snapshot():
            manager.release(entry.reservation_id)
        report["ledger_empty"] = not manager.snapshot()
        try:
            report["after"] = observe()
        except (OSError, ValueError, TypeError, KeyError):
            if report["status"] == "observed":
                report.update(status="blocked", reason="replay_post_release_observation_failed")
        if not report["ledger_empty"]:
            report.update(status="blocked", reason="replay_ledger_not_empty")
    return report


def probe(root: Path, *, source: str, tree: str, digest: str) -> dict:
    result = {"schema": "korgis-qwen4-allocation-replay-v1", "status": "blocked",
              "reason": "not_checked", "scope": "shared_host_exploratory",
              "model_manifest_sha256": None, "model_loaded": False, "inference_exercised": False,
              "load_authorized": False, "resident_discount_applied": False,
              "physical_upper_bound": None, "observation": None}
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
        observation = execute(binary, path, observer=observer, manager=manager,
                              reserve=max(2*1024**3, settings.headroom_bytes))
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
    args = parser.parse_args()
    result = probe(args.candidate_dir, source=args.expected_source,
                   tree=args.expected_tree, digest=args.expected_binary_sha256)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
