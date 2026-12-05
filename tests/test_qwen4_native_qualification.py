from types import SimpleNamespace
import json

import pytest

from local_llm_server import qwen4_native_qualification as q


def test_native_report_must_be_physical_and_bounded():
    sample = {"process_physical_footprint_bytes": 100,
              "device_available_bytes": 200, "device_total_or_recommended_bytes": 300}
    data = {"schema": "korgis-native-buffer-calibration-v1", "backend": "metal",
            "paravirtual_device": False, "requested_bytes": 8*q._MIB,
            "backend_buffer_bytes": 8*q._MIB, "staging_cap_bytes": q._MIB,
            "copy_verified": True, "model_loaded": False, "inference_exercised": False,
            "load_authorized": False, "physical_upper_bound": None,
            **{p: sample.copy() for p in ("before","allocated","touched","released")}}
    assert q.parse_report(json.dumps(data), "8", 8*q._MIB) == data
    data["paravirtual_device"] = True
    with pytest.raises(ValueError):
        q.parse_report(json.dumps(data), "8", 8*q._MIB)
    data["paravirtual_device"] = False
    data["touched"]["process_physical_footprint_bytes"] = 1024**3
    with pytest.raises(ValueError):
        q.parse_report(json.dumps(data), "8", 8*q._MIB)


def test_refused_reservation_does_not_spawn(monkeypatch):
    from pathlib import Path
    from local_llm_server.resource_manager import AdmissionDecision
    host = {"derived_pressure": "normal", "available_memory_source": "measured",
            "swap_source": "measured", "available_memory_bytes": 8*1024**3,
            "swap_used_bytes": 0}
    manager = SimpleNamespace(reserve=lambda *a, **k: SimpleNamespace(
        decision=AdmissionDecision.REJECT, reason="refused"))
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    result = q.run_case(Path("not-a-binary"), "8", 8*q._MIB, manager=manager,
                        observe=lambda: host, baseline=host, reserve=2*1024**3)
    assert result["status"] == "blocked" and result["reason"] == "refused"


def test_payload_plan_checks_entire_expert_and_row_ranges():
    data = {"ple_row_layout": {"shard_index": 0, "file_offset_bytes": 64,
                              "row_count": 8, "row_stride_bytes": 16},
            "streaming_layout": {"all_detected_routed_groups_complete": True,
               "layers": [{"ranges": {"down": {"shard_index": 0, "file_offset_bytes": 256,
                            "tensor_bytes": 128, "expert_stride_bytes": 32}}}]}}
    headers = [SimpleNamespace(file_bytes=1024, tensors=[
        SimpleNamespace(name="output.weight", nbytes=32, file_offset=0)])]
    assert q.payload_plan(data, headers) == [
        ("static",0,0,32,32), ("ple",0,64,128,16), ("experts",0,256,128,32)]
    data["streaming_layout"]["layers"][0]["ranges"]["down"]["tensor_bytes"] = 33
    with pytest.raises(ValueError):
        q.payload_plan(data, headers)


def test_candidate_identity_and_binary_digest_are_pinned(tmp_path):
    import hashlib
    binary = tmp_path / q._BIN
    binary.write_bytes(b"fixture")
    digest = hashlib.sha256(b"fixture").hexdigest()
    identity = {"schema": "korgis-native-buffer-calibration-artifact-v1",
                "korgis_checkout_commit": "a"*40, "korgis_checkout_tree": "b"*40,
                "upstream_commit": q._UPSTREAM, "binary_sha256": digest,
                "backend": "metal", "allowed_mib": list(q._SIZES),
                "payload_modes": list(q._PAYLOAD), "model_loaded": False,
                "inference_exercised": False, "load_authorized": False}
    (tmp_path / "identity.json").write_text(json.dumps(identity))
    assert q.verify_candidate(tmp_path, "a"*40, "b"*40, digest, payload=True) == binary
    with pytest.raises(ValueError):
        q.verify_candidate(tmp_path, "c"*40, "b"*40, digest, payload=True)
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError):
        q.verify_candidate(tmp_path, "a"*40, "b"*40, digest, payload=True)


def test_native_guard_rejects_swap_growth():
    host = {"derived_pressure": "normal", "available_memory_source": "measured",
            "swap_source": "measured", "available_memory_bytes": 8*1024**3,
            "swap_used_bytes": 0}
    q.require_host(host, host, 2*1024**3)
    with pytest.raises(ValueError, match="native_swap_growth"):
        q.require_host(host | {"swap_used_bytes": 129*q._MIB}, host, 2*1024**3)
