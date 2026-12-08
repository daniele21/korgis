"""Actual local Qwen4 loader qualification; separate from serving and replay."""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
from pathlib import Path

from .artifact_identity import sha256_file
from .artifact_verification import ArtifactVerificationStore
from .qwen4_allocation_replay import (
    _METADATA_ALLOWANCE, _MIB, _PADDING, _TOTAL, _WARNING_FLOOR,
    _WarningReplayManager, execute, preflight_window, warning_preflight,
)
from .qwen4_component_sample import inspect_local_bundle
from .qwen4_native_qualification import _MANIFEST, _UPSTREAM
from .resource_manager import AdmissionDecision, ReservationKind, ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver

_BIN = "korgis-qwen4-guarded-loader"
_SINGLE = 2048*_MIB
_SETTLE_BYTES = 64*_MIB
_MAX_REQUESTS = 512


class _LoaderLedger(_WarningReplayManager):
    """Diagnostic transient ledger, actual indivisible native requests only."""
    _stage_cap = _SINGLE+_PADDING


def verify_artifact(root: Path, source: str, tree: str, digest: str) -> Path:
    binary, identity = root / _BIN, root / "identity.json"
    if (binary.is_symlink() or identity.is_symlink() or not binary.is_file()
            or identity.stat().st_size > 8192
            or any(not re.fullmatch(r"[a-f0-9]{40}", x) for x in (source, tree))
            or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError("invalid_guarded_loader_artifact")
    expected = {"schema": "korgis-qwen4-guarded-loader-artifact-v2",
                "single_cap_bytes": _SINGLE, "payload_cap_bytes": _TOTAL,
                "korgis_checkout_commit": source, "korgis_checkout_tree": tree,
                "upstream_commit": _UPSTREAM, "binary_sha256": digest,
                "scope": "isolated_actual_load_only", "inference_exercised": False,
                "serving_authorized": False}
    if json.loads(identity.read_text()) != expected or sha256_file(binary) != digest:
        raise ValueError("guarded_loader_identity_mismatch")
    return binary.resolve()


def _footprint(event: dict, allowance: int) -> None:
    value = event.get("footprint_bytes")
    if type(value) is not int or not 0 < value <= allowance:
        raise ValueError("guarded_loader_footprint_unavailable_or_exceeded")


def _checkpoint(event: dict, stage: str, allowance: int) -> None:
    if (set(event) != {"event", "model_bytes", "context_bytes", "compute_bytes", "footprint_bytes"}
            or event["event"] != stage):
        raise ValueError("guarded_loader_phase_mismatch")
    parts = [event[k] for k in ("model_bytes", "context_bytes", "compute_bytes")]
    if any(type(n) is not int or n < 0 for n in parts) or sum(parts) > _TOTAL:
        raise ValueError("guarded_loader_geometry_exceeded")
    if ((stage == "model_loaded" and (parts[0] == 0 or parts[1:] != [0,0]))
            or (stage == "context_ready" and not all(parts))
            or (stage == "released" and any(parts))):
        raise ValueError("guarded_loader_geometry_invalid")
    _footprint(event, allowance)


def run_load_protocol(channel, manager, *, report: dict, observe, permit, settle=None, http_trial=None) -> None:
    """Grant real native buffer requests. No mock replay sizes or resident discount."""
    if settle is None:
        raise ValueError("guarded_loader_requires_stabilization")
    allowance = _METADATA_ALLOWANCE
    requested = 0
    since_settle = 0
    sequence = 0
    stage = "model_loaded"
    report["model_loaded"] = None
    report["context_ready"] = None
    report["native_refusal"] = None
    report["stabilization"] = []

    def stabilize(label):
        result = settle(observe)
        report["stabilization"].append({"stage":label, **result})
        if not result["stable"]:
            raise ValueError("guarded_loader_not_stable")

    def commit(key, *, actual=None):
        decision = manager.commit(key, observed_bytes=actual)
        if decision.decision is not AdmissionDecision.ADMIT:
            report["admission_refusal"] = decision.reason
            raise ValueError("guarded_loader_commit_refused")

    channel.send("begin")
    # Account the metadata allowance before granting the first real buffer.
    metadata_committed = False
    while True:
        if stage == "serving":
            event = channel.receive(finished=http_trial.done, timeout=http_trial.completion_timeout)
            if event is None:
                report["http"] = http_trial.result()
                channel.child.terminate()
                return
        else:
            event = channel.receive()
        kind = event.get("event")
        if kind == "native_refusal":
            if event.get("reason") == "allocation_cap" and type(event.get("bytes")) is int:
                report["native_refusal"] = {"reason":"allocation_cap","bytes":event["bytes"]}
            raise ValueError("guarded_loader_native_refusal")
        if not metadata_committed:
            commit("metadata")
            metadata_committed = True
            stabilize("metadata")
        if kind == "request":
            size = event.get("bytes")
            if (stage == "released" or set(event) != {"event", "id", "kind", "bytes"}
                    or event["id"] != sequence+1 or type(event["id"]) is not int
                    or event["kind"] not in ("buffer","mapping") or type(size) is not int
                    or not 0 < size <= _SINGLE or requested+size > _TOTAL
                    or sequence >= _MAX_REQUESTS):
                raise ValueError("guarded_loader_request_invalid")
            sequence += 1
            key = "native-"+str(sequence)
            observe()
            report["pending_request"] = event.copy()
            decision = manager.reserve(key, size+_PADDING, kind=ReservationKind.TRANSIENT)
            if decision.decision is not AdmissionDecision.ADMIT:
                report["admission_refusal"] = decision.reason
                raise ValueError("guarded_loader_reservation_refused")
            requested += size
            allowance += size+_PADDING
            permit(allowance)
            channel.send("admit "+str(sequence))
            completed = channel.receive()
            actual = completed.get("bytes")
            if (set(completed) != {"event","id","bytes","footprint_bytes"}
                    or completed["event"] != "allocated" or completed["id"] != sequence
                    or type(completed["id"]) is not int or type(actual) is not int
                    or not size <= actual <= size+_PADDING):
                raise ValueError("guarded_loader_allocation_invalid")
            _footprint(completed, allowance)
            report["stages"].append({"request":event, "allocated":completed, "host":observe()})
            commit(key, actual=actual)
            report["pending_request"] = None
            since_settle += actual
            if since_settle >= _SETTLE_BYTES:
                stabilize(sequence)
                since_settle = 0
            channel.send("continue "+str(sequence))
            continue
        _checkpoint(event, stage, allowance)
        if stage == "released":
            report["released"] = event
            channel.send("continue released")
            return
        if stage == "context_ready" and event["model_bytes"] != report["model_loaded"]["model_bytes"]:
            raise ValueError("guarded_loader_model_geometry_changed")
        report[stage] = event
        stabilize(stage)
        since_settle = 0
        channel.send("continue "+stage)
        if stage == "context_ready" and http_trial is not None:
            http_trial.start()
            stage = "serving"
        else:
            stage = "context_ready" if stage == "model_loaded" else "released"


def probe(root: Path, *, source: str, tree: str, digest: str) -> dict:
    report = {"schema":"korgis-qwen4-guarded-loader-v1", "status":"blocked",
              "reason":"not_checked", "scope":"isolated_actual_load_only",
              "model_manifest_sha256":None, "model_loaded":False, "context_ready":False,
              "inference_exercised":False, "serving_authorized":False,
              "resident_discount_applied":False, "physical_upper_bound":None,
              "shadow_preflight":None, "warning_preflight":None, "observation":None}
    try:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        binary = verify_artifact(root, source, tree, digest)
        diagnostic, receipt = inspect_local_bundle(ArtifactVerificationStore(), _MANIFEST)
        report["bundle_diagnostic"] = diagnostic
        if receipt is None or diagnostic["registry_matches_receipt"] is not True:
            raise ValueError("verified_qwen4_bundle_required")
        report["model_manifest_sha256"] = receipt.sha256
        settings = ResourcePolicySettings.from_environment()
        # None means automatic host protection on Darwin, not disabled.
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        ordinary = ResourceManager(settings.budget, host_observer=observer)
        reserve = max(_WARNING_FLOOR, settings.headroom_bytes)
        window = preflight_window(observer, ordinary, warning_reserve=reserve)
        report["shadow_preflight"] = window
        warning = warning_preflight(window, reserve)
        report["warning_preflight"] = warning
        if not warning["eligible"]:
            raise ValueError("guarded_loader_preflight_not_eligible")
        manager = _LoaderLedger(settings.budget, host_observer=observer)
        observation = execute(binary, Path(receipt.artifact_path), observer=observer,
                              manager=manager, reserve=reserve, warning_trial=True,
                              protocol=run_load_protocol)
        report["observation"] = observation
        report["model_loaded"] = observation.get("model_loaded") is not None
        report["context_ready"] = observation.get("context_ready") is not None
        if not receipt.matches_file():
            raise ValueError("bundle_changed_during_guarded_load")
        report.update(status=observation["status"], reason=observation["reason"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "guarded_loader_unavailable"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir",type=Path,required=True)
    parser.add_argument("--expected-source",required=True)
    parser.add_argument("--expected-tree",required=True)
    parser.add_argument("--expected-binary-sha256",required=True)
    parser.add_argument("--confirm-isolated-load",action="store_true",required=True)
    args = parser.parse_args()
    report = probe(args.candidate_dir, source=args.expected_source,
                   tree=args.expected_tree,digest=args.expected_binary_sha256)
    print(json.dumps(report,sort_keys=True))
    return 0 if report["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
