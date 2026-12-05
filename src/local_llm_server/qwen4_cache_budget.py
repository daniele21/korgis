"""Diagnostic cache sizing for out-of-core candidates, not an admission policy.

All inputs must describe disjoint physical allocation bounds in the same
configuration. Serialized GGUF sizes and no_alloc figures alone do not
establish those bounds. The caller must not use a plan as load authorization.
"""
from __future__ import annotations

from dataclasses import dataclass

from .memory_envelope import MemoryEnvelope

_MIB = 1024**2
_REQUIRED = frozenset({
    "static_weights", "ple_working_set", "context_cache", "compute_peak",
    "host_maps_and_scales", "io_staging", "kernel_page_cache", "runtime_overhead",
})


@dataclass(frozen=True, slots=True)
class CacheBudgetPlan:
    status: str
    reason: str
    runtime_ceiling_bytes: int | None = None
    mandatory_bytes: int | None = None
    candidate_cache_bytes: int | None = None

    def as_dict(self) -> dict:
        return {
            "status": self.status, "reason": self.reason,
            "runtime_ceiling_bytes": self.runtime_ceiling_bytes,
            "mandatory_bytes": self.mandatory_bytes,
            "candidate_cache_bytes": self.candidate_cache_bytes,
            "load_authorized": False, "admission_discount_allowed": False,
            "device_memory_safety_claim": False,
        }


def plan_cache(
    mandatory: MemoryEnvelope, *, host_available_bytes: int | None,
    metal_working_set_bytes: int | None, configured_usable_bytes: int | None,
    reserve_bytes: int, minimum_cache_bytes: int, requested_cache_bytes: int,
) -> CacheBudgetPlan:
    """Clamp cache to remaining capacity; reject missing/overlapping accounting.

    The caller supplies remaining host/Metal/configured capacity for this
    runtime, not total system RAM. The reserve is additional to mandatory
    components; neither the reserve nor the cache is part of that envelope.
    None configured cap means there is no configured cap.
    """
    required_numbers = (reserve_bytes, minimum_cache_bytes, requested_cache_bytes)
    optional_numbers = (host_available_bytes, metal_working_set_bytes, configured_usable_bytes)
    if (any(type(n) is not int or n < 0 for n in required_numbers)
            or any(n is not None and (type(n) is not int or n < 0) for n in optional_numbers)
            or minimum_cache_bytes == 0 or requested_cache_bytes == 0):
        raise ValueError("invalid_cache_plan_inputs")
    if host_available_bytes is None or metal_working_set_bytes is None:
        return CacheBudgetPlan("blocked", "capacity_unavailable")
    limits = [host_available_bytes, metal_working_set_bytes]
    if configured_usable_bytes is not None:
        limits.append(configured_usable_bytes)
    ceiling = max(0, min(limits) - reserve_bytes)
    names = [c.name for c in mandatory.components]
    if (set(names) != _REQUIRED or len(names) != len(_REQUIRED)
            or mandatory.override_total_bytes is not None
            or not mandatory.complete
            or any(type(c.bytes) is not int or c.bytes < 0 or not c.required
                   for c in mandatory.components)):
        return CacheBudgetPlan("blocked", "mandatory_bounds_unavailable", ceiling)
    fixed = mandatory.accounted_bytes
    assert fixed is not None
    if fixed > ceiling:
        return CacheBudgetPlan("blocked", "mandatory_exceeds_capacity", ceiling, fixed)
    # Round down to the actual launcher granularity, never round the floor down.
    candidate = min(requested_cache_bytes, ceiling - fixed) // _MIB * _MIB
    if candidate < minimum_cache_bytes:
        return CacheBudgetPlan("blocked", "minimum_cache_does_not_fit", ceiling, fixed)
    return CacheBudgetPlan("planned", "diagnostic_only", ceiling, fixed, candidate)
