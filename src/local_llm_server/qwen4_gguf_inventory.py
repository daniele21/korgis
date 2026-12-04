"""Path-free Qwen4 PLE and routed-expert inventory (no inference)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .artifact_identity import ArtifactVerificationReceipt
from .gguf_metadata import InventoryError, bundle_headers
from .memory_envelope import resident_memory_envelope

_GIB = 1024**3
_KEYS = {"qwen4exp.expert_count", "qwen4exp.expert_used_count", "qwen4exp.block_count"}
_ROUTED = re.compile(r"blk\.(\d{1,4})\.ffn_(gate|up|down|gate_up)_exps\.weight")
_TABLE = "per_layer_token_embd.weight"


def inventory(path: Path, *, hash_bundle: bool = False) -> dict:
    report = {
        "schema": "korgis-qwen4-gguf-inventory-v1",
        "status": "blocked", "reason": "not_checked", "inventory": None,
        "artifact_sha256": None, "artifact_identity_verified": False,
        "inference_exercised": False, "device_memory_safety_claim": False,
        "load_authorized": False, "resident_discount_applied": False,
        "tensor_payload_read_for_hash": False,
    }
    try:
        headers = bundle_headers(path, _KEYS)
        meta = headers[0].metadata
        if meta.get("general.architecture") != "qwen4exp":
            raise InventoryError("unsupported_architecture")
        experts, active, layers = (meta.get(k) for k in (
            "qwen4exp.expert_count", "qwen4exp.expert_used_count", "qwen4exp.block_count"
        ))
        if not all(type(v) is int for v in (experts, active, layers)) or not (
            1 <= active <= experts <= 4096 and 1 <= layers <= 512
        ):
            raise InventoryError("invalid_or_missing_moe_metadata")
        tensors = [t for h in headers for t in h.tensors]
        ple = [t for t in tensors if t.name == _TABLE]
        if len(ple) != 1 or len(ple[0].dims) != 2:
            raise InventoryError("missing_or_invalid_ple_table")
        routed_by_layer: dict[int, int] = {}
        ranges_by_layer: dict[int, dict] = {}
        for shard, header in enumerate(headers):
            for tensor in header.tensors:
                match = _ROUTED.fullmatch(tensor.name)
                if not match:
                    continue
                layer, role = int(match[1]), match[2]
                if (layer >= layers or len(tensor.dims) != 3 or tensor.dims[2] != experts
                        or tensor.nbytes % experts):
                    raise InventoryError("invalid_routed_expert_layout")
                roles = ranges_by_layer.setdefault(layer, {})
                if role in roles:
                    raise InventoryError("invalid_routed_expert_layout")
                roles[role] = {
                    "shard_index": shard, "file_offset_bytes": tensor.file_offset,
                    "tensor_bytes": tensor.nbytes, "expert_stride_bytes": tensor.nbytes // experts,
                    "dims": list(tensor.dims), "ggml_type": tensor.kind,
                }
                routed_by_layer[layer] = routed_by_layer.get(layer, 0) + tensor.nbytes
        if not routed_by_layer:
            raise InventoryError("missing_routed_expert_tensors")
        total = sum(t.nbytes for t in tensors)
        ple_bytes = ple[0].nbytes
        routed = sum(routed_by_layer.values())
        disk = sum(h.file_bytes for h in headers)
        # Layout-only eligibility: no backend/kernel or RAM qualification.
        stream_layers = []
        for layer, roles in sorted(ranges_by_layer.items()):
            keys = set(roles)
            layout = "unsupported"
            if keys in ({"gate", "up", "down"}, {"gate_up", "down"}):
                down = roles["down"]["dims"]
                if keys == {"gate", "up", "down"}:
                    gate, up = roles["gate"]["dims"], roles["up"]["dims"]
                    if gate == up and gate[:2] == down[:2][::-1]:
                        layout = "separate"
                elif roles["gate_up"]["dims"][:2] == [down[1], 2 * down[0]]:
                    layout = "fused"
            stream_layers.append({
                "layer": layer, "layout": layout, "ranges": roles,
                "one_expert_payload_bytes": routed_by_layer[layer] // experts,
            })
        # Shared banks can reuse slots across same-layout layers. This is a
        # weight-only floor, not the native allocation (scales, alignment,
        # device placement, extra slots and context buffers are excluded).
        layout_slots = {}
        complete = all(row["layout"] != "unsupported" for row in stream_layers)
        if complete:
            for row in stream_layers:
                signature = tuple(
                    (role, tuple(spec["dims"]), spec["ggml_type"], spec["expert_stride_bytes"])
                    for role, spec in sorted(row["ranges"].items())
                )
                layout_slots[signature] = row["one_expert_payload_bytes"]
        scenarios = []
        for mode in ("off", "auto", "on"):
            lazy = ple_bytes if mode == "on" or (mode == "auto" and ple_bytes > 4 * _GIB) else 0
            scenarios.append({
                "lazy_mode": mode, "candidate_lazy_payload_bytes": lazy,
                "other_tensor_payload_bytes": total - lazy,
                "source": "v1.1.1_metadata_arithmetic_not_ram",
            })
        # Use the canonical envelope; no inferred discount, no zero for unknown overhead.
        envelope = resident_memory_envelope({"model_path": str(path),
                                            "resource_model_weights_bytes": disk})
        data = {
            "architecture": "qwen4exp", "shard_count": len(headers),
            "shard_disk_bytes": [h.file_bytes for h in headers],
            "artifact_file_bytes": disk, "tensor_count": len(tensors),
            "tensor_payload_bytes": total, "routed_expert_payload_bytes": routed,
            "expert_count": experts, "active_expert_count": active,
            "ple_table_payload_bytes": ple_bytes,
            "ple_row_layout": {
                "source": "metadata_only_not_backend_qualification",
                "shard_index": next(i for i, h in enumerate(headers) if ple[0] in h.tensors),
                "file_offset_bytes": ple[0].file_offset,
                "row_count": ple[0].dims[1],
                "row_stride_bytes": ple_bytes // ple[0].dims[1],
                "ggml_type": ple[0].kind,
                "dims": list(ple[0].dims),
            },
            "other_non_ple_non_routed_payload_bytes": total - routed - ple_bytes,
            "layers": [{"layer": i, "routed_payload_bytes": n} for i, n in sorted(routed_by_layer.items())],
            "lazy_scenarios": scenarios,
            "streaming_layout": {
                "source": "metadata_only_not_backend_qualification",
                "all_detected_routed_groups_complete": complete,
                "maximum_expert_tensor_bytes": max(
                    spec["expert_stride_bytes"] for row in stream_layers
                    for spec in row["ranges"].values()
                ),
                "maximum_active_layer_payload_bytes": active * max(
                    row["one_expert_payload_bytes"] for row in stream_layers
                ) if complete else None,
                "shared_bank_weight_only_floor_bytes": (
                    active * sum(layout_slots.values()) if complete else None
                ),
                "detected_tensor_layout_count": len(layout_slots) if complete else None,
                "layers": stream_layers,
                "one_expert_per_detected_layer_payload_bytes": routed // experts,
                "minimum_active_per_detected_layer_payload_bytes": active * (routed // experts),
            },
            "conservative_resident_envelope": envelope.as_dict(),
            "kv_cache_bytes": None, "compute_buffer_bytes": None,
            "page_cache_and_lazy_staging_bytes": None,
            "projector_included": False,
        }
        if hash_bundle:
            report["tensor_payload_read_for_hash"] = True
            receipt = ArtifactVerificationReceipt.for_gguf_bundle("qwen4-pilot", path)
            if receipt.size_bytes != disk:
                raise InventoryError("artifact_changed_during_inventory")
            report.update(artifact_sha256=receipt.sha256, artifact_identity_verified=True,
                          digest_kind="gguf-numbered-shards-v1")
        report.update(status="described", reason="metadata_only", inventory=data)
    except ValueError as exc:
        # Only known bounded codes are surfaced; unexpected errors may contain paths.
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "inventory_invalid"
    except OSError:
        report["reason"] = "artifact_unavailable"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--hash-bundle", action="store_true",
                        help="Explicitly read every shard to hash the manifest; no model load")
    args = parser.parse_args(argv)
    result = inventory(args.model_path, hash_bundle=args.hash_bundle)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["status"] == "described" else 2


if __name__ == "__main__":
    raise SystemExit(main())
