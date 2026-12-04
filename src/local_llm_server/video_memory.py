"""LTX memory planning diagnostics using the shared MemoryEnvelope contract.

Never equate serialized weights, native budget, process RSS and physical RAM.
No new admission owner, resident discount or automatic placement change.
"""
from __future__ import annotations

from pathlib import Path

from .memory_envelope import MemoryComponent, MemoryEnvelope
from .tensor_inventory import inspect_tensor_file
from .video_runtime import artifact_paths

_PHASES = {"text_encoding": ("--llm", "te"), "diffusion": ("--diffusion-model", "diffusion"),
           "audio_vae": ("--audio-vae", "vae"), "video_vae": ("--vae", "vae")}
_GIB = 1024**3


def describe_video_memory(root: Path, plan: dict) -> dict:
    paths = artifact_paths(plan.get("text_encoder", "bf16"))
    artifacts = {phase: inspect_tensor_file(root / paths[flag])
                 for phase, (flag, _) in _PHASES.items()}
    files = [a["file_bytes"] for a in artifacts.values()]
    payloads = [a["tensor_payload_bytes"] for a in artifacts.values()]
    phases = {}
    for phase, (_, module) in _PHASES.items():
        artifact = artifacts[phase]
        payload = artifact["tensor_payload_bytes"]
        # These components describe only the active serialized weights. Actual
        # cached weights, staging, converted weights and workspace are unknown.
        envelope = MemoryEnvelope(scope="video_phase_serialized_weight_accounting", components=(
            MemoryComponent("serialized_active_weights", payload, "artifact_metadata"),
            MemoryComponent("retained_other_weights", None, "unobserved"),
            MemoryComponent("compute_workspace", None, "unobserved"),
            MemoryComponent("staging_and_backend_overhead", None, "unobserved"),
        ))
        budget_bytes = plan["backend_budget_gib"] * _GIB
        phases[phase] = {
            "requested_placement": plan["placement"].get(module),
            "compute_backend": "metal",
            "serialized_active_weight_bytes": payload,
            "serialized_weights_exceed_backend_budget": None if payload is None else payload > budget_bytes,
            "envelope": envelope.as_dict(),
        }
    return {
        "schema": "korgis-video-memory-v1",
        "scope": "metadata_and_requested_placement_not_effective_residency",
        "artifact_disk_bytes": sum(files) if all(x is not None for x in files) else None,
        "serialized_tensor_bytes": sum(payloads) if all(x is not None for x in payloads) else None,
        "artifacts": artifacts, "phases": phases,
        "backend_budget_bytes": plan["backend_budget_gib"] * _GIB,
        "host_available_estimate_gib": plan.get("available_gib"),
        "host_headroom_gib": plan.get("headroom_gib"),
        "load_authorized": False, "resident_discount_applied": False,
        "phase_eviction_control": "native_backend_only",
    }


def summarize_phase_samples(samples: list[dict]) -> dict:
    """Summarize explicitly tagged samples; never infer past phase boundaries."""
    result = {}
    for phase in (*_PHASES, "saving"):
        values = [s for s in samples if s.get("observed_phase") == phase]
        if not values:
            continue
        row = {"sample_count": len(values)}
        for key, op, label in (
            ("native_rss_bytes", max, "max_sampled_native_rss_bytes"),
            ("available_memory_bytes", min, "min_sampled_available_bytes"),
            ("compressed_physical_bytes", max, "max_sampled_compressed_bytes"),
            ("swap_used_bytes", max, "max_sampled_swap_used_bytes"),
        ):
            numbers = [s[key] for s in values if s.get(key) is not None]
            row[label] = op(numbers) if numbers else None
        gpu = [s["gpu_utilization_pct"] for s in values if s.get("gpu_utilization_pct") is not None]
        row["sample_mean_gpu_utilization_pct"] = round(sum(gpu) / len(gpu), 2) if gpu else None
        result[phase] = row
    return {"scope": "last_observed_native_marker_at_sampling_not_exact_phase_boundaries",
            "phases": result, "unattributed_samples": sum(s.get("observed_phase") not in (*_PHASES, "saving") for s in samples)}
