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
from pathlib import Path
from typing import BinaryIO

from .gguf_metadata import InventoryError, parse_header

_GIB = 1024**3
_MAX_LAYERS = 512
_METADATA_KEYS = {"general.architecture", "general.alignment", "split.count",
                  "split.no", "olmoe.expert_count", "olmoe.expert_used_count",
                  "olmoe.block_count", "olmoe.embedding_length",
                  "olmoe.feed_forward_length"}
_EXPERT = re.compile(r"blk\.(\d{1,4})\.ffn_(gate|up|down)_exps\.weight")
_OTHER_EXPERT = re.compile(r"blk\.\d{1,4}\.ffn_.*_exps\.weight")


def _positive(metadata: dict, key: str, maximum: int) -> int:
    value = metadata.get(key)
    if type(value) is not int or not 1 <= value <= maximum:
        raise InventoryError("invalid_or_missing_moe_metadata")
    return value


def _parse(stream: BinaryIO, file_bytes: int, cache_gib: tuple[int, ...]) -> dict:
    parsed = parse_header(stream, file_bytes, _METADATA_KEYS)
    metadata = parsed.metadata
    tensor_count = len(parsed.tensors)
    if metadata.get("general.architecture") != "olmoe":
        raise InventoryError("unsupported_architecture")
    if metadata.get("split.count", 1) != 1 or metadata.get("split.no", 0) != 0:
        raise InventoryError("split_gguf_unsupported")
    experts = _positive(metadata, "olmoe.expert_count", 4096)
    active = _positive(metadata, "olmoe.expert_used_count", experts)
    layers = _positive(metadata, "olmoe.block_count", _MAX_LAYERS)
    embedding = _positive(metadata, "olmoe.embedding_length", 1_000_000)
    ff = _positive(metadata, "olmoe.feed_forward_length", 1_000_000)
    layer_bytes = [0] * layers
    layer_roles: list[set[str]] = [set() for _ in range(layers)]
    total = sum(t.nbytes for t in parsed.tensors)
    for tensor in parsed.tensors:
        name, dims, nbytes = tensor.name, tensor.dims, tensor.nbytes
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
