from __future__ import annotations

import hashlib
import json

import pytest

from local_llm_server.llama_server_compat import LLAMA_CPP_V111_RELEASE_COMMIT
from local_llm_server.qwen4_candidate_preflight import candidate_identity, preflight, working_set_description

_SOURCE = "a" * 40


def _candidate(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = bin_dir / "llama-server-qwen4-experimental"
    # Deliberately not executable: the preflight must not launch it.
    binary.write_bytes(b"synthetic candidate")
    receipt = {
        "schema": "korgis-qwen4-experimental-build-v1", "backend": "metal",
        "upstream_commit": LLAMA_CPP_V111_RELEASE_COMMIT, "korgis_checkout_commit": _SOURCE,
        "korgis_checkout_tree": "b" * 40, "patched_source_commit": "c" * 40,
        "patched_source_tree": "d" * 40, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "official_release": False, "model_inference_exercised": False,
        "device_memory_safety_claim": False,
        "verified_cli_flags": ["--load-mode", "--lazy-mode", "--cpu-moe", "--no-repack",
                               "--moe-cache-mib", "--moe-cache-cpu-share", "--parallel"],
        "private": str(tmp_path),
    }
    (tmp_path / "candidate-identity.json").write_text(json.dumps(receipt), encoding="utf-8")
    return binary, receipt


def test_candidate_identity_is_path_free_and_read_only(tmp_path):
    binary, receipt = _candidate(tmp_path)
    identity = candidate_identity(tmp_path, _SOURCE)
    assert identity["binary_sha256"] == receipt["binary_sha256"]
    assert str(tmp_path) not in str(identity)
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="candidate_binary_digest_mismatch"):
        candidate_identity(tmp_path, _SOURCE)


@pytest.mark.parametrize("key,value", [
    ("official_release", True), ("backend", "cpu"), ("patched_source_commit", LLAMA_CPP_V111_RELEASE_COMMIT),
    ("korgis_checkout_commit", "e" * 40), ("verified_cli_flags", ["--parallel"]),
    ("model_inference_exercised", True), ("device_memory_safety_claim", True),
])
def test_candidate_identity_rejects_mismatched_receipt(tmp_path, key, value):
    _, receipt = _candidate(tmp_path)
    receipt[key] = value
    (tmp_path / "candidate-identity.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError):
        candidate_identity(tmp_path, _SOURCE)


def _inventory():
    return {
        "artifact_file_bytes": 1000, "tensor_payload_bytes": 900,
        "routed_expert_payload_bytes": 500, "ple_table_payload_bytes": 300,
        "other_non_ple_non_routed_payload_bytes": 100,
        "streaming_layout": {"all_detected_routed_groups_complete": True,
                             "shared_bank_weight_only_floor_bytes": 100},
    }


def test_working_set_description_never_turns_payload_into_ram():
    result = working_set_description(_inventory(), 1024)
    assert result["device_cache_budget_bytes"] == 1024**3
    assert result["io_staging_ceiling_bytes"] == 64 * 1024**2
    assert result["qualified_working_set_bytes"] is None
    assert result["physical_peak_bytes"] is None
    assert result["ple_working_set_bytes"] is None
    assert result["admission_discount_allowed"] is False
    assert result["all_model_layers_qualified"] is False


def test_working_set_rejects_incomplete_layout_and_invalid_budget():
    data = _inventory()
    data["streaming_layout"]["all_detected_routed_groups_complete"] = False
    with pytest.raises(ValueError, match="incomplete_detected_expert_layout"):
        working_set_description(data, 1024)
    with pytest.raises(ValueError, match="unsupported_candidate_cache_budget"):
        working_set_description(_inventory(), 512)


def test_preflight_without_model_receipt_never_authorizes_load(tmp_path, monkeypatch):
    _candidate(tmp_path)
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    monkeypatch.setenv("LOCAL_LLM_ARTIFACT_VERIFICATION_DIR", str(tmp_path / "empty"))
    report = preflight(tmp_path / "missing.gguf", tmp_path, expected_source=_SOURCE, cache_mib=1024)
    assert report["status"] == "blocked"
    assert report["reason"] == "verified_qwen4_bundle_required"
    assert report["load_authorized"] is False
    assert report["inference_exercised"] is False
    assert str(tmp_path) not in str(report)
