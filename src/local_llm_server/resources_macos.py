"""macOS resource observation adapter.

Apple Silicon uses unified memory, so this adapter never invents a separate GPU
VRAM pool. Total/available host memory and process RSS are derived from public
OS counters; unsupported measurements remain explicitly unavailable.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable

from .resources import ResourceValue, ResourceValueSource, SystemResourceSnapshot

CommandRunner = Callable[[tuple[str, ...]], str]


class MacOSResourceObserver:
    def __init__(
        self,
        *,
        run_command: CommandRunner | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_command = run_command or _default_run_command
        self._clock = clock

    def snapshot(self) -> SystemResourceSnapshot:
        total = _read_total_memory(self._run_command)
        available, compressed_physical, compressed_logical = _read_vm_memory(self._run_command)
        swap = _read_swap_usage(self._run_command)
        rss = read_process_rss(os.getpid(), run_command=self._run_command)
        return SystemResourceSnapshot(
            captured_at_monotonic=self._clock(),
            platform="darwin",
            total_memory_bytes=total,
            available_memory_bytes=available,
            # Apple Silicon shares system/unified memory. Reporting a separate
            # accelerator pool would double-count capacity and mislead B2.
            accelerator_memory_bytes=ResourceValue.unavailable("bytes"),
            process_rss_bytes=rss,
            thermal_pressure=ResourceValue.unavailable("level"),
            swap_used_bytes=swap,
            compressed_physical_bytes=compressed_physical,
            compressed_logical_bytes=compressed_logical,
        )


def read_process_rss(
    pid: int,
    *,
    run_command: CommandRunner | None = None,
) -> ResourceValue:
    """Read RSS for one owned macOS PID without treating failure as zero."""
    if isinstance(pid, bool) or pid <= 0:
        return ResourceValue.unavailable("bytes")
    runner = run_command or _default_run_command
    try:
        raw = runner(("ps", "-o", "rss=", "-p", str(pid))).strip()
        value = int(raw) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return ResourceValue.unavailable("bytes")
    if value < 0:
        return ResourceValue.unavailable("bytes")
    return ResourceValue(value, ResourceValueSource.MEASURED, "bytes")


def _read_total_memory(run_command: CommandRunner) -> ResourceValue:
    try:
        raw = run_command(("sysctl", "-n", "hw.memsize")).strip()
        value = int(raw)
    except (OSError, ValueError, subprocess.SubprocessError):
        return ResourceValue.unavailable("bytes")
    if value <= 0:
        return ResourceValue.unavailable("bytes")
    return ResourceValue(value, ResourceValueSource.MEASURED, "bytes")


def _read_vm_memory(run_command: CommandRunner) -> tuple[ResourceValue, ResourceValue, ResourceValue]:
    """Collect availability and compressor counters from the same vm_stat sample.

    Free + inactive + speculative is an estimate, not guaranteed allocatable
    memory. Compressor pages remain occupied; logical savings are not new RAM.
    """
    unknown = ResourceValue.unavailable("bytes")
    try:
        raw = run_command(("vm_stat",))
    except (OSError, subprocess.SubprocessError):
        return unknown, unknown, unknown
    page_size = _parse_page_size(raw)
    if page_size is None:
        return unknown, unknown, unknown
    counters = _parse_vm_stat_counters(raw)

    def pages(*names: str) -> ResourceValue:
        for name in names:
            count = counters.get(name)
            if count is not None and count >= 0:
                return ResourceValue(count * page_size, ResourceValueSource.MEASURED, "bytes")
        return unknown

    required = ("Pages free", "Pages inactive", "Pages speculative")
    available = unknown
    if all(key in counters and counters[key] >= 0 for key in required):
        available = ResourceValue(
            sum(counters[key] for key in required) * page_size,
            ResourceValueSource.ESTIMATED, "bytes",
        )
    return (
        available,
        pages("Pages occupied by compressor", "Pages used by VM compressor"),
        pages("Pages stored in compressor", "Uncompressed pages"),
    )


def _read_available_memory(run_command: CommandRunner) -> ResourceValue:
    return _read_vm_memory(run_command)[0]


def _read_swap_usage(run_command: CommandRunner) -> ResourceValue:
    """Current swap occupancy, not cumulative swap-in/out counters."""
    unknown = ResourceValue.unavailable("bytes")
    try:
        raw = run_command(("sysctl", "-n", "vm.swapusage"))
    except (OSError, subprocess.SubprocessError):
        return unknown
    # Require a complete unit token; a decimal or unsupported suffix must
    # never backtrack to a bare integer interpreted as bytes.
    match = re.search(
        r"\bused\s*=\s*(\d+(?:\.\d+)?)\s*([KMGT](?:i?B)?|B)(?=\s|$|\))",
        raw,
        re.IGNORECASE,
    )
    if not match:
        return unknown
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    value = int(float(match.group(1)) * scale[match.group(2)[0].upper() if match.group(2).upper() != "B" else ""])
    # sysctl prints rounded human-readable values.
    return ResourceValue(value, ResourceValueSource.ESTIMATED, "bytes")


def _parse_page_size(raw: str) -> int | None:
    match = re.search(r"page size of\s+(\d+)\s+bytes", raw, flags=re.IGNORECASE)
    if not match:
        return None
    value = int(match.group(1))
    return value if value > 0 else None


def _parse_vm_stat_counters(raw: str) -> dict[str, int]:
    counters: dict[str, int] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        digits = value.strip().rstrip(".")
        try:
            counters[key.strip()] = int(digits)
        except ValueError:
            continue
    return counters


def _default_run_command(command: tuple[str, ...]) -> str:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return result.stdout
