"""Read-only GGUF v3 OLMoE tensor inventory for the pinned streaming pilot.

No tensor payload is read or mapped. Quantized payload sizes and predicted
expert slots are metadata-derived, not RAM measurements or admission inputs.
Unsupported formats fail closed; this is not a general GGUF validator.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import struct
from math import prod
from pathlib import Path
from typing import BinaryIO

_GIB = 1024**3
_MAX_HEADER = 128 * 1024**2
_MAX_ENTRIES = 100_000
_MAX_ARRAY = 2_000_000
_MAX_STRING = 1024**2
_MAX_LAYERS = 512
# GGML block size and serialized bytes for the initial Q4_K_M pilot.
# Pinned llama.cpp 1248fd8, gguf-py/gguf/constants.py, GGML_QUANT_SIZES.
_QUANT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),
          6: (32, 22), 7: (32, 24), 8: (32, 34),
          10: (256, 84), 11: (256, 110), 12: (256, 144),
          13: (256, 176), 14: (256, 210), 30: (1, 2)}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_METADATA_KEYS = {"general.architecture", "general.alignment", "split.count",
                  "split.no", "olmoe.expert_count", "olmoe.expert_used_count",
                  "olmoe.block_count", "olmoe.embedding_length",
                  "olmoe.feed_forward_length"}
_EXPERT = re.compile(r"blk\.(\d{1,4})\.ffn_(gate|up|down)_exps\.weight")
_OTHER_EXPERT = re.compile(r"blk\.\d{1,4}\.ffn_.*_exps\.weight")


class InventoryError(ValueError):
    """Bounded reason code; never contains an artifact path or raw metadata."""


class _Header:
    def __init__(self, stream: BinaryIO, file_bytes: int):
        self.stream = stream
        self.limit = min(file_bytes, _MAX_HEADER)

    def _bound(self, size: int) -> None:
        if size < 0 or self.stream.tell() + size > self.limit:
            raise InventoryError("header_truncated_or_limit_exceeded")

    def read(self, size: int) -> bytes:
        self._bound(size)
        data = self.stream.read(size)
        if len(data) != size:
            raise InventoryError("header_truncated_or_limit_exceeded")
        return data

    def skip(self, size: int) -> None:
        self._bound(size)
        self.stream.seek(size, os.SEEK_CUR)

    def number(self, fmt: str):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self, retain: bool = True):
        size = self.number("Q")
        if size > _MAX_STRING:
            raise InventoryError("string_limit_exceeded")
        if not retain:
            self.skip(size)
            return None
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InventoryError("invalid_metadata_encoding") from exc

    def value(self, kind: int, retain: bool = False):
        if kind in _SCALARS:
            if retain:
                return self.number(_SCALARS[kind])
            self.skip(struct.calcsize("<" + _SCALARS[kind]))
        elif kind == 8:
            return self.string(retain)
        elif kind == 9:
            if retain:
                raise InventoryError("invalid_required_metadata_type")
            item_kind, count = self.number("I"), self.number("Q")
            if count > _MAX_ARRAY:
                raise InventoryError("array_limit_exceeded")
            if item_kind in _SCALARS:
                self.skip(count * struct.calcsize("<" + _SCALARS[item_kind]))
            elif item_kind == 8:
                for _ in range(count):
                    self.string(False)
            else:
                raise InventoryError("unsupported_metadata_type")
        else:
            raise InventoryError("unsupported_metadata_type")
        return None


def _positive(metadata: dict, key: str, maximum: int) -> int:
    value = metadata.get(key)
    if type(value) is not int or not 1 <= value <= maximum:
        raise InventoryError("invalid_or_missing_moe_metadata")
    return value


def _parse(stream: BinaryIO, file_bytes: int, cache_gib: tuple[int, ...]) -> dict:
    header = _Header(stream, file_bytes)
    if header.read(4) != b"GGUF" or header.number("I") != 3:
        raise InventoryError("unsupported_gguf_format")
    tensor_count, metadata_count = header.number("Q"), header.number("Q")
    if not 0 < tensor_count <= _MAX_ENTRIES or metadata_count > _MAX_ENTRIES:
        raise InventoryError("entry_limit_exceeded")

    metadata: dict = {}
    seen_keys: set[str] = set()
    for _ in range(metadata_count):
        key, kind = header.string(), header.number("I")
        if key in seen_keys:
            raise InventoryError("duplicate_metadata_key")
        seen_keys.add(key)
        if key in _METADATA_KEYS:
            if kind not in ({8} if key == "general.architecture" else {0, 2, 4, 10}):
                raise InventoryError("invalid_required_metadata_type")
            metadata[key] = header.value(kind, True)
        else:
            header.value(kind)

    if metadata.get("general.architecture") != "olmoe":
        raise InventoryError("unsupported_architecture")
    if metadata.get("split.count", 1) != 1 or metadata.get("split.no", 0) != 0:
        raise InventoryError("split_gguf_unsupported")
    experts = _positive(metadata, "olmoe.expert_count", 4096)
    active = _positive(metadata, "olmoe.expert_used_count", experts)
    layers = _positive(metadata, "olmoe.block_count", _MAX_LAYERS)
    embedding = _positive(metadata, "olmoe.embedding_length", 1_000_000)
    ff = _positive(metadata, "olmoe.feed_forward_length", 1_000_000)
    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
        raise InventoryError("invalid_alignment")

    spans: list[tuple[int, int]] = []
    names: set[str] = set()
    layer_bytes = [0] * layers
    layer_roles: list[set[str]] = [set() for _ in range(layers)]
    total = 0
    for _ in range(tensor_count):
        name, ndim = header.string(), header.number("I")
        if name in names:
            raise InventoryError("duplicate_tensor_name")
        names.add(name)
        if not 1 <= ndim <= 4:
            raise InventoryError("invalid_tensor_shape")
        dims = tuple(header.number("Q") for _ in range(ndim))
        kind, offset = header.number("I"), header.number("Q")
        if kind not in _QUANT:
            raise InventoryError("unsupported_tensor_quantization")
        block, block_bytes = _QUANT[kind]
        if not all(dims) or dims[0] % block:
            raise InventoryError("invalid_tensor_shape")
        nbytes = (dims[0] // block) * prod(dims[1:]) * block_bytes
        if offset % alignment or offset + nbytes > file_bytes:
            raise InventoryError("invalid_tensor_span")
        spans.append((offset, offset + nbytes))
        total += nbytes

        match = _EXPERT.fullmatch(name)
        if match:
            layer, role = int(match[1]), match[2]
            expected = (ff, embedding, experts) if role == "down" else (embedding, ff, experts)
            if layer >= layers or dims != expected or role in layer_roles[layer]:
                raise InventoryError("invalid_routed_expert_layout")
            layer_roles[layer].add(role)
            layer_bytes[layer] += nbytes
        elif _OTHER_EXPERT.fullmatch(name):
            # Unexpected routed weight layout: do not infer a smaller budget.
            raise InventoryError("unsupported_routed_expert_layout")

    if any(roles != {"gate", "up", "down"} for roles in layer_roles):
        raise InventoryError("incomplete_routed_expert_layout")
    data_start = (stream.tell() + alignment - 1) // alignment * alignment
    end = 0
    for start, stop in sorted(spans):
        if start < end or data_start + stop > file_bytes:
            raise InventoryError("overlapping_or_truncated_tensor_payload")
        end = stop

    routed = sum(layer_bytes)
    per_slot = routed // experts
    non_routed = total - routed
    scenarios = []
    for gib in cache_gib:
        budget = gib * _GIB
        slots = max(budget // per_slot, active)
        if slots > 2**32 - 1:
            raise InventoryError("cache_slot_count_overflow")
        enabled = slots < experts
        cache = slots * per_slot if enabled else 0
        scenarios.append({
            "configured_cache_bytes": budget,
            "predicted_slots_per_layer": slots if enabled else None,
            "streaming_predicted_enabled": enabled,
            "reason": "cache_covers_all_experts" if not enabled else "slot_arithmetic_only",
            "predicted_cache_payload_bytes": cache,
            "minimum_active_slots_exceed_budget": active * per_slot > budget,
            "hypothetical_weight_payload_bytes": non_routed + cache if enabled else total,
        })
    return {
        "architecture": "olmoe", "tensor_count": tensor_count,
        "layer_count": layers, "expert_count": experts, "active_expert_count": active,
        "artifact_file_bytes": file_bytes,
        "tensor_payload_bytes": total,
        "metadata_padding_and_other_bytes": file_bytes - total,
        "routed_expert_payload_bytes": routed,
        "non_routed_tensor_payload_bytes": non_routed,
        "one_expert_per_layer_payload_bytes": per_slot,
        "minimum_active_expert_payload_bytes": active * per_slot,
        "layers": [{"layer": i, "routed_payload_bytes": size,
                    "one_expert_payload_bytes": size // experts}
                   for i, size in enumerate(layer_bytes)],
        "cache_scenarios": scenarios,
        "kv_cache_bytes": None,
        "compute_buffer_bytes": None,
        "backend_overhead_bytes": None,
        "io_staging_and_page_cache_bytes": None,
    }


def inventory(path: Path, cache_gib: tuple[int, ...] = (1, 2)) -> dict:
    """Describe metadata; never authorize a load or modify admission estimates."""
    report = {
        "schema": "korgis-moe-gguf-inventory-v1",
        "status": "blocked",
        "reason": "not_checked",
        "source": "metadata_derived",
        "artifact_sha256": None,
        "artifact_identity_verified": False,
        "tensor_payload_read": False,
        "inference_exercised": False,
        "device_memory_safety_claim": False,
        "resident_discount_applied": False,
        "load_authorized": False,
        "inventory": None,
    }
    try:
        if not cache_gib or len(cache_gib) > 16 or any(
            type(gib) is not int or not 1 <= gib <= 1024 for gib in cache_gib
        ):
            raise InventoryError("invalid_cache_budget")
        # Reject non-regular files before opening (e.g. pipes/devices).
        if not stat.S_ISREG(path.stat().st_mode):
            raise InventoryError("regular_file_required")
        with path.open("rb", buffering=0) as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise InventoryError("regular_file_required")
            result = _parse(stream, before.st_size, cache_gib)
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns
            ):
                raise InventoryError("artifact_changed_during_inventory")
        report.update(status="described", reason="metadata_only", inventory=result)
    except InventoryError as exc:
        report["reason"] = str(exc)
    except OSError:
        report["reason"] = "artifact_unavailable"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--cache-gib", action="append", type=int)
    args = parser.parse_args(argv)
    result = inventory(args.model_path, tuple(args.cache_gib or (1, 2)))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "described" else 2


if __name__ == "__main__":
    raise SystemExit(main())
