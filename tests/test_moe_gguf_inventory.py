"""Synthetic metadata fixtures; no model download or native inference."""
from __future__ import annotations

import json
import struct

import pytest

from local_llm_server.moe_gguf_inventory import inventory


def _string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _write(path, *, architecture="olmoe", experts=8, active=2, layers=2,
           embedding=256, ff=256, split=1, quant=12, missing=False,
           overlap=False, truncate=False, extra_metadata=()):
    metadata = [
        ("general.architecture", 8, _string(architecture)),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("split.count", 4, struct.pack("<I", split)),
        ("olmoe.expert_count", 4, struct.pack("<I", experts)),
        ("olmoe.expert_used_count", 4, struct.pack("<I", active)),
        ("olmoe.block_count", 4, struct.pack("<I", layers)),
        ("olmoe.embedding_length", 4, struct.pack("<I", embedding)),
        ("olmoe.feed_forward_length", 4, struct.pack("<I", ff)),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _string("a") + _string("b")),
        *extra_metadata,
    ]
    tensors = []
    offset = 0

    def add(name, dims, kind, size):
        nonlocal offset
        tensors.append(_string(name) + struct.pack("<I", len(dims)) +
                       struct.pack("<" + "Q" * len(dims), *dims) +
                       struct.pack("<IQ", kind, 0 if overlap else offset))
        offset += (size + 31) // 32 * 32

    for layer in range(layers):
        for role in ("gate", "up", "down"):
            if missing and layer == 0 and role == "up":
                continue
            dims = (ff, embedding, experts) if role == "down" else (embedding, ff, experts)
            add(f"blk.{layer}.ffn_{role}_exps.weight", dims, quant,
                embedding * ff * experts // 256 * 144)
    add("token_embd.weight", (256, 16), 1, 8192)
    add("blk.0.ffn_gate_inp.weight", (256, experts), 1, 512 * experts)
    add("blk.0.ffn_up_shexp.weight", (256, 16), 1, 8192)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, kind, raw in metadata:
        header += _string(key) + struct.pack("<I", kind) + raw
    header += b"".join(tensors)
    start = (len(header) + 31) // 32 * 32
    # Sparse fixture: metadata sizes can represent multi-GiB weights without
    # materializing real tensors or reading/writing their payload.
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate(start + offset - (32 if truncate else 0))
    return path


def test_inventory_counts_quantized_routed_and_non_routed_payload(tmp_path):
    path = _write(tmp_path / "private-model.gguf")
    report = inventory(path)
    assert report["status"] == "described"
    data = report["inventory"]
    expected = 2 * 3 * 256 * 256 * 8 // 256 * 144
    assert data["routed_expert_payload_bytes"] == expected
    assert data["non_routed_tensor_payload_bytes"] == 8192 * 2 + 4096
    assert data["one_expert_per_layer_payload_bytes"] == expected // 8
    assert data["layers"][0]["routed_payload_bytes"] == expected // 2
    assert data["kv_cache_bytes"] is None
    assert data["cache_scenarios"][0]["streaming_predicted_enabled"] is False
    assert data["cache_scenarios"][0]["hypothetical_weight_payload_bytes"] == data["tensor_payload_bytes"]
    assert report["load_authorized"] is False
    assert report["resident_discount_applied"] is False
    assert report["artifact_identity_verified"] is False
    assert str(tmp_path) not in json.dumps(report)


def test_native_slot_arithmetic_minimum_and_full_cache_fallback(tmp_path):
    path = _write(tmp_path / "large.gguf", embedding=8192, ff=8192, experts=16, active=8)
    data = inventory(path, (1, 4))["inventory"]
    per_slot = 2 * 3 * 8192 * 8192 // 256 * 144
    assert data["one_expert_per_layer_payload_bytes"] == per_slot
    first, second = data["cache_scenarios"]
    assert first["predicted_slots_per_layer"] == 8
    assert first["minimum_active_slots_exceed_budget"] is True
    assert first["predicted_cache_payload_bytes"] == 8 * per_slot
    assert second["streaming_predicted_enabled"] is False
    assert second["reason"] == "cache_covers_all_experts"


@pytest.mark.parametrize(("kwargs", "reason"), [
    ({"architecture": "llama"}, "unsupported_architecture"),
    ({"split": 2}, "split_gguf_unsupported"),
    ({"active": 9}, "invalid_or_missing_moe_metadata"),
    ({"quant": 99}, "unsupported_tensor_quantization"),
    ({"missing": True}, "incomplete_routed_expert_layout"),
    ({"overlap": True}, "overlapping_or_truncated_tensor_payload"),
    ({"truncate": True}, "overlapping_or_truncated_tensor_payload"),
    ({"embedding": 257}, "invalid_tensor_shape"),
    ({"extra_metadata": (("olmoe.expert_count", 4, struct.pack("<I", 8)),)}, "duplicate_metadata_key"),
    ({"extra_metadata": (("private", 9, struct.pack("<IQ", 8, 2_000_001)),)}, "array_limit_exceeded"),
])
def test_inventory_refuses_unsupported_or_malformed_artifacts(tmp_path, kwargs, reason):
    report = inventory(_write(tmp_path / "private.gguf", **kwargs))
    assert report["status"] == "blocked"
    assert report["reason"] == reason
    assert report["inventory"] is None
    assert report["load_authorized"] is False
    assert str(tmp_path) not in json.dumps(report)


def test_truncated_header_and_invalid_budget(tmp_path):
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"GGUF")
    assert inventory(path)["reason"] == "header_truncated_or_limit_exceeded"
    assert inventory(path, (True,))["reason"] == "invalid_cache_budget"
    assert inventory(tmp_path / "missing")["reason"] == "artifact_unavailable"
