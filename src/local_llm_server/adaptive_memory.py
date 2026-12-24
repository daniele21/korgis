"""Conservative, inspectable memory plans for stable-diffusion.cpp.

Placement is decided at process startup; automatic placement is delegated to
the native runtime. No phase eviction or hard host memory guarantee is implied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .resources import SystemResourceSnapshot

GIB = 1024 ** 3
MemoryProfile = Literal["automatic", "performance", "low-memory"]
PROFILES = ("automatic", "performance", "low-memory")


@dataclass(frozen=True)
class MemoryPlan:
    profile: MemoryProfile
    budget_gib: int
    prefetch: bool
    headroom_gib: int
    available_gib: float | None
    total_gib: float | None
    warnings: tuple[str, ...]
    compressed_physical_gib: float | None = None
    compressed_logical_gib: float | None = None
    swap_used_gib: float | None = None
    force_low_memory: bool = False
    extended_flash_attention: bool = False
    vae_direct_convolution: bool = False
    residency_trace: bool = False

    @property
    def placement(self) -> dict[str, str]:
        if self.profile == "automatic":
            return {key: "auto" for key in ("diffusion", "te", "vae")}
        if self.profile == "performance":
            return {"diffusion": "metal", "te": "disk", "vae": "metal"}
        return {"diffusion": "disk", "te": "disk", "vae": "cpu"}

    def arguments(self) -> list[str]:
        args = ["--backend", "metal", "--max-vram", str(self.budget_gib)]
        if self.profile == "automatic":
            args += ["--auto-fit", "on"]
        else:
            args += ["--params-backend", ",".join(f"{k}={v}" for k, v in self.placement.items())]
        if not self.prefetch:
            args.append("--disable-prefetch")
        # Preserve the legacy diffusion-only baseline unless explicitly opted in.
        args += ["--flash-attn", "auto,diffusion=on" if self.extended_flash_attention else "off,diffusion=on"]
        if self.vae_direct_convolution:
            args += ["--conv-direct", "auto,vae=on"]
        if self.residency_trace:
            args += ["--log-level", "debug"]
        return args

    def public(self) -> dict:
        return {
            "profile": self.profile, "backend_budget_gib": self.budget_gib,
            "headroom_gib": self.headroom_gib, "prefetch": self.prefetch,
            "available_gib": self.available_gib, "total_gib": self.total_gib,
            "placement": self.placement, "arguments": self.arguments(),
            "compressed_physical_gib": self.compressed_physical_gib,
            "compressed_logical_gib": self.compressed_logical_gib,
            "swap_used_gib": self.swap_used_gib,
            "force_low_memory": self.force_low_memory,
            "extended_flash_attention": self.extended_flash_attention,
            "vae_direct_convolution": self.vae_direct_convolution,
            "residency_trace": self.residency_trace,
            "warnings": list(self.warnings), "scope": "startup_plan_not_effective_residency",
        }


def plan_memory(
    snapshot: SystemResourceSnapshot,
    profile: MemoryProfile = "automatic",
    budget_gib: int | None = None,
    prefetch: bool | None = None,
    headroom_gib: int = 4,
    *,
    force_low_memory: bool = False,
    extended_flash_attention: bool = False,
    vae_direct_convolution: bool = False,
    residency_trace: bool = False,
) -> MemoryPlan:
    if profile not in PROFILES:
        raise ValueError("Unknown memory profile.")
    if not 2 <= headroom_gib <= 16:
        raise ValueError("Headroom must be 2–16 GiB.")
    total = snapshot.total_memory_bytes.value
    available = snapshot.available_memory_bytes.value
    total_gib = total / GIB if total is not None else None
    available_gib = available / GIB if available is not None else None
    # Integrated GPUs share physical host memory: never add RAM and VRAM.
    ceilings = [int(x) - headroom_gib for x in (total_gib, available_gib) if x is not None]
    ceiling = min(ceilings) if ceilings else None
    warnings = ["Backend budget is not a hard cap on unified memory; keep other heavy runtimes unloaded."]
    def gib(value):
        return value.value / GIB if value.value is not None else None

    compressed_physical = gib(snapshot.compressed_physical_bytes)
    compressed_logical = gib(snapshot.compressed_logical_bytes)
    swap = gib(snapshot.swap_used_bytes)
    if compressed_physical is not None and compressed_physical > 0:
        warnings.append(f"Compressor occupies {compressed_physical:.1f} GiB of physical RAM; compression savings are already reflected in availability.")
    if swap is not None and swap > 0:
        warnings.append(f"Current swap occupancy: {swap:.1f} GiB. This is not a swap rate; monitor pressure and consider low-memory streaming if swapping increases.")
    if force_low_memory:
        if total_gib is None or total_gib < 8:
            raise ValueError("Forced low-memory startup requires at least 8 GiB of observed physical RAM.")
        # Explicit override of the availability gate, not extra physical memory.
        # Keep streaming placement fixed, but allow a larger graph workspace.
        # The physical-memory ceiling remains enforced below.
        profile, prefetch = "low-memory", False
        if budget_gib is None:
            budget_gib = min(8, int(total_gib) - headroom_gib)
        if budget_gib > 22:
            raise ValueError("Forced streaming budget must not exceed 22 GiB.")
        warnings.append("Forced startup: the normal available-memory admission check is bypassed. Native allocations can still fail, and macOS may swap heavily or become unresponsive.")
    if budget_gib is None:
        if ceiling is None:
            raise ValueError("Memory observation unavailable; specify an explicit budget.")
        if ceiling < 4:
            observed = f"{available_gib:.1f} GiB available (host estimate)" if available_gib is not None else f"{total_gib:.1f} GiB physical memory"
            raise ValueError(
                f"Insufficient memory for automatic startup: {observed}; "
                f"{headroom_gib} GiB headroom + 4 GiB minimum backend budget requires at least "
                f"{headroom_gib + 4} GiB. "
                + (f"Compressor occupies {compressed_physical:.1f} GiB; " if compressed_physical is not None else "")
                + "Unload other models or close memory-heavy apps, then retry."
            )
        budget_gib = min(22, ceiling)
    if not 4 <= budget_gib <= 256:
        raise ValueError("Backend budget must be 4–256 GiB; close competing workloads if memory is low.")
    if total_gib is not None and budget_gib > int(total_gib) - headroom_gib:
        raise ValueError("Budget exceeds physical memory minus requested headroom.")
    if available_gib is not None and budget_gib > int(available_gib) - headroom_gib:
        warnings.append("Current available memory is below requested budget plus headroom; recheck after stopping the existing runtime.")
    if profile == "performance":
        warnings.append("Resident diffusion and VAE weights can reduce decode workspace; this profile is experimental.")
    if available_gib is None:
        warnings.append("Available memory is unobserved.")
    if extended_flash_attention:
        warnings.append("Native auto Flash Attention probing for other modules is experimental; actual kernels depend on Metal support.")
    if residency_trace:
        warnings.append("Native debug tracing can increase log volume and perturb timings; use only for diagnostics, not ordinary benchmark comparisons.")
    if vae_direct_convolution:
        warnings.append("Direct VAE convolution is experimental on Metal: compare output quality and speed; unsupported kernels may fail.")
    return MemoryPlan(profile, budget_gib, prefetch if prefetch is not None else profile != "low-memory",
                      headroom_gib, available_gib, total_gib, tuple(warnings),
                      compressed_physical, compressed_logical, swap, force_low_memory,
                      extended_flash_attention, vae_direct_convolution, residency_trace)
