"""Small and sparse GGUF shard fixtures; no real artifacts or model load."""
from __future__ import annotations

import json
import struct
import os

import pytest

from local_llm_server.artifact_identity import ArtifactVerificationReceipt
from local_llm_server.artifact_verification import ArtifactVerificationStore
from local_llm_server.gguf_artifacts import gguf_shard_paths
from local_llm_server.memory_envelope import resident_memory_envelope
from local_llm_server.model_sources import resolve_registry_model
from local_llm_server.qwen4_gguf_inventory import inventory
from local_llm_server.runtime_identity_capture import _verified_artifact_evidence


def _s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _part(path, index, entries, *, count=3, rows=8, layers=1):
    kv = [
        ("general.architecture", 8, _s("qwen4exp")),
        ("split.no", 2, struct.pack("<H", index)),
        ("split.count", 2, struct.pack("<H", 2)),
        ("split.tensors.count", 5, struct.pack("<i", count)),
        ("qwen4exp.expert_count", 4, struct.pack("<I", 8)),
        ("qwen4exp.expert_used_count", 4, struct.pack("<I", 2)),
        ("qwen4exp.block_count", 4, struct.pack("<I", layers)),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kv))
    for key, kind, value in kv:
        header += _s(key) + struct.pack("<I", kind) + value
    offset = 0
    for name in entries:
        dims = (256, rows) if name == "per_layer_token_embd.weight" else (
            (2, 256, 8) if "down_exps." in name else
            (256, 4, 8) if "gate_up_exps." in name else
            (256, 2, 8) if "_exps." in name else (256, 2)
        )
        size = 2
        for dim in dims:
            size *= dim
        header += _s(name) + struct.pack("<I", len(dims)) + struct.pack(
            "<" + "Q" * len(dims), *dims
        ) + struct.pack("<IQ", 1, offset)
        offset += size
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate((len(header) + 31) // 32 * 32 + offset)


def _bundle(tmp_path, *, rows=8, wrong_count=False, duplicate=False):
    first = tmp_path / "private-00001-of-00002.gguf"
    second = tmp_path / "private-00002-of-00002.gguf"
    _part(first, 0, ["per_layer_token_embd.weight", "blk.0.ffn_gate_exps.weight"],
          rows=rows, count=4 if wrong_count else 3)
    _part(second, 1, ["per_layer_token_embd.weight" if duplicate else "token_embd.weight"])
    return first, second


def test_qwen_inventory_and_full_accounting(tmp_path):
    first, second = _bundle(tmp_path)
    (tmp_path / "mmproj-F32.gguf").write_bytes(b"projector")
    report = inventory(first)
    assert report["status"] == "described"
    data = report["inventory"]
    assert data["shard_count"] == 2
    assert data["ple_table_payload_bytes"] == 256 * 8 * 2
    from local_llm_server.gguf_metadata import bundle_headers
    table = bundle_headers(first)[0].tensors[0]
    assert data["ple_row_layout"] == {
        "source": "metadata_only_not_backend_qualification",
        "shard_index": 0, "file_offset_bytes": table.file_offset,
        "row_count": 8, "row_stride_bytes": 512, "ggml_type": 1, "dims": [256, 8],
    }
    assert data["routed_expert_payload_bytes"] == 256 * 2 * 8 * 2
    assert data["artifact_file_bytes"] == first.stat().st_size + second.stat().st_size
    assert data["lazy_scenarios"][1]["candidate_lazy_payload_bytes"] == 0
    assert data["lazy_scenarios"][2]["candidate_lazy_payload_bytes"] == 4096
    envelope = resident_memory_envelope({"model_path": str(first), "size_gb": 1,
                                         "resource_model_weights_bytes": 1})
    assert envelope.as_dict()["components"]["model_weights"]["bytes"] == data["artifact_file_bytes"]
    assert not report["resident_discount_applied"]
    assert not report["load_authorized"]
    assert str(tmp_path) not in json.dumps(report)


def test_auto_threshold_is_strictly_greater_than_four_gib(tmp_path):
    first, second = _bundle(tmp_path, rows=8 * 1024**2)
    result = inventory(first)["inventory"]
    assert result["ple_table_payload_bytes"] == 4 * 1024**3
    assert result["lazy_scenarios"][1]["candidate_lazy_payload_bytes"] == 0
    _part(first, 0, ["per_layer_token_embd.weight", "blk.0.ffn_gate_exps.weight"],
          rows=8 * 1024**2 + 1)
    result = inventory(first)["inventory"]
    assert result["lazy_scenarios"][1]["candidate_lazy_payload_bytes"] > 4 * 1024**3


def test_missing_shard_and_non_first_fail_closed(tmp_path):
    first, second = _bundle(tmp_path)
    with pytest.raises(ValueError):
        gguf_shard_paths(second)
    second.unlink()
    assert inventory(first)["status"] == "blocked"
    assert not resolve_registry_model("demo", {}, tmp_path, backend="llama_server",
                                      explicit_path=str(first)).downloaded
    with pytest.raises(ValueError, match="shard"):
        resident_memory_envelope({"model_path": str(first), "size_gb": 1})


@pytest.mark.parametrize("kwargs", [{"wrong_count": True}, {"duplicate": True}])
def test_bad_cross_shard_metadata(tmp_path, kwargs):
    first, _ = _bundle(tmp_path, **kwargs)
    assert inventory(first)["status"] == "blocked"
    with pytest.raises(ValueError):
        ArtifactVerificationReceipt.for_gguf_bundle("demo", first)


def test_receipt_all_shards_and_invalidation(tmp_path):
    first, second = _bundle(tmp_path)
    receipt = ArtifactVerificationReceipt.for_gguf_bundle("demo", first)
    store = ArtifactVerificationStore(tmp_path / "receipts")
    store.save(receipt)
    assert store.valid_for_file("demo", first) == receipt
    assert receipt.size_bytes == first.stat().st_size + second.stat().st_size
    cfg = {"model": "demo", "model_path": str(first)}
    assert _verified_artifact_evidence(cfg, store=store) == (receipt.sha256, receipt.size_bytes)
    assert inventory(first, hash_bundle=True)["artifact_sha256"] == receipt.sha256
    with second.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"\xff")
    assert store.valid_for_file("demo", first) is None
    assert _verified_artifact_evidence({**cfg, "artifact_sha256": receipt.sha256},
                                       store=store) == (None, None)
    assert ArtifactVerificationReceipt.for_gguf_bundle("demo", first).sha256 != receipt.sha256


def test_refuse_first_file_only_receipt(tmp_path):
    first, _ = _bundle(tmp_path)
    with pytest.raises(ValueError, match="manifest"):
        ArtifactVerificationReceipt.for_file("demo", first, sha256="0" * 64)


def test_public_identity_reports_complete_bundle_and_rejects_stale_pin(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from local_llm_server.identity_api import _runtime_identity_payload

    first, second = _bundle(tmp_path)
    monkeypatch.setenv("LOCAL_LLM_ARTIFACT_VERIFICATION_DIR", str(tmp_path / "receipts"))
    receipt = ArtifactVerificationReceipt.for_gguf_bundle("demo", first)
    ArtifactVerificationStore().save(receipt)
    runtime = SimpleNamespace(
        key="demo", model_id="demo", engine=SimpleNamespace(),
        cfg={"model_id": "demo", "model_path": str(first), "backend": "fake",
             "backend_version": "test", "artifact_sha256": receipt.sha256},
    )
    public = _runtime_identity_payload(runtime)["model"]
    assert public["artifact_size_bytes"] == receipt.size_bytes
    assert public["artifact_digest_kind"] == "gguf-numbered-shards-v1"
    assert public["shard_count"] == 2
    assert public["artifact_digest"] == "sha256:" + receipt.sha256
    assert str(tmp_path) not in json.dumps(public)
    second.unlink()
    public = _runtime_identity_payload(runtime)["model"]
    assert public["artifact_digest"] is None
    assert "artifact_size_bytes" not in public
    assert public["verification"] == "available_unverified"


def test_public_identity_does_not_attach_reverified_shards_to_old_runtime(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from local_llm_server.identity_api import _runtime_identity_payload
    from local_llm_server.runtime_identity_capture import capture_verified_runtime_identity

    first, second = _bundle(tmp_path)
    monkeypatch.setenv("LOCAL_LLM_ARTIFACT_VERIFICATION_DIR", str(tmp_path / "receipts"))
    store = ArtifactVerificationStore()
    store.save(ArtifactVerificationReceipt.for_gguf_bundle("demo", first))
    runtime = SimpleNamespace(
        key="demo", model_id="demo", engine=SimpleNamespace(),
        cfg={"model_id": "demo", "model_path": str(first), "backend": "fake",
             "backend_version": "test"},
    )
    assert capture_verified_runtime_identity(runtime) is not None
    assert _runtime_identity_payload(runtime)["runtime"]["evidence_grade"] == "verified"
    with second.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"\xff")
    store.save(ArtifactVerificationReceipt.for_gguf_bundle("demo", first))
    public = _runtime_identity_payload(runtime)
    assert public["runtime"]["fingerprint"] is None
    assert public["model"]["artifact_digest"] is None


@pytest.mark.parametrize("fused", [False, True])
def test_streaming_ranges_across_shards(tmp_path, fused):
    first = tmp_path / "private-00001-of-00002.gguf"
    second = tmp_path / "private-00002-of-00002.gguf"
    gates = ["blk.0.ffn_gate_up_exps.weight"] if fused else [
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"]
    count = 2 + len(gates)
    _part(first, 0, ["per_layer_token_embd.weight", *gates], count=count)
    _part(second, 1, ["blk.0.ffn_down_exps.weight"], count=count)
    result = inventory(first)["inventory"]["streaming_layout"]
    assert result["all_detected_routed_groups_complete"]
    assert result["maximum_expert_tensor_bytes"] == (2048 if fused else 1024)
    assert result["maximum_active_layer_payload_bytes"] == 6144
    assert result["shared_bank_weight_only_floor_bytes"] == 6144
    assert result["detected_tensor_layout_count"] == 1
    layer = result["layers"][0]
    assert layer["layout"] == ("fused" if fused else "separate")
    down = layer["ranges"]["down"]
    assert down["shard_index"] == 1
    assert down["file_offset_bytes"] + down["tensor_bytes"] == second.stat().st_size
    assert down["expert_stride_bytes"] * 8 == down["tensor_bytes"]
    assert layer["one_expert_payload_bytes"] == 3 * 256 * 2 * 2
    gate = layer["ranges"]["gate_up" if fused else "gate"]
    assert gate["shard_index"] == 0
    assert gate["file_offset_bytes"] >= 4096
    # In the synthetic fixture the last selected slab ends exactly at EOF.
    with second.open("r+b", buffering=0) as stream:
        stream.seek(down["file_offset_bytes"] + 7 * down["expert_stride_bytes"])
        stream.write(b"sentinel")
        assert os.pread(stream.fileno(), 8, down["file_offset_bytes"] +
                        7 * down["expert_stride_bytes"]) == b"sentinel"


def test_incomplete_stream_layout_is_not_qualified(tmp_path):
    first, _ = _bundle(tmp_path)
    report = inventory(first)
    assert report["status"] == "described"
    assert not report["inventory"]["streaming_layout"]["all_detected_routed_groups_complete"]
    assert report["inventory"]["streaming_layout"]["shared_bank_weight_only_floor_bytes"] is None
    assert not report["load_authorized"]


def test_shared_bank_floor_counts_layouts_not_layers(tmp_path):
    first = tmp_path / "private-00001-of-00002.gguf"
    second = tmp_path / "private-00002-of-00002.gguf"
    _part(first, 0, ["per_layer_token_embd.weight",
                     "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                     "blk.0.ffn_down_exps.weight"], count=7, layers=2)
    _part(second, 1, ["blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight",
                      "blk.1.ffn_down_exps.weight"], count=7, layers=2)
    report = inventory(first)
    layout = report["inventory"]["streaming_layout"]
    assert layout["detected_tensor_layout_count"] == 1
    assert layout["shared_bank_weight_only_floor_bytes"] == 6144
    assert layout["minimum_active_per_detected_layer_payload_bytes"] == 12288
    assert not report["resident_discount_applied"]
    assert not report["load_authorized"]
