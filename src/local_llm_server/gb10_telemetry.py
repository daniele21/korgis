"""Opt-in GB10 device-wide telemetry; no inference, no GPU memory accounting."""
from __future__ import annotations

import csv
import math
import platform
import subprocess
import time
from typing import Callable

from .resources import ResourceValue, ResourceValueSource

_FIELDS = (
    ("utilization.gpu", "gpu_utilization_pct", "percent", 100.0),
    ("utilization.memory", "memory_controller_utilization_pct", "percent", 100.0),
    ("temperature.gpu", "gpu_temperature_c", "celsius", 150.0),
    ("power.draw", "reported_power_w", "watts", None),
    ("clocks.current.sm", "sm_clock_mhz", "MHz", None),
    ("clocks.current.memory", "memory_clock_mhz", "MHz", None),
)
_NAMES = {"NVIDIA GB10", "NVIDIA GB10 Grace Blackwell Superchip"}


def _run(args: tuple[str, ...]) -> str:
    return subprocess.run(
        args, check=True, capture_output=True, text=True, timeout=2
    ).stdout


def sample_gb10(
    *, runner: Callable[[tuple[str, ...]], str] = _run,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    """Return one bounded sample; unreported metrics remain null."""
    started = clock()
    metrics = {key: ResourceValue.unavailable(unit) for _, key, unit, _ in _FIELDS}
    recognized = False
    if platform.system() == "Linux" and platform.machine().lower() in {"aarch64", "arm64"}:
        try:
            raw = runner(("nvidia-smi", "--query-gpu=name," + ",".join(f[0] for f in _FIELDS),
                          "--format=csv,noheader,nounits"))
            rows = list(csv.reader(raw.strip().splitlines(), skipinitialspace=True))
            if len(rows) == 1 and len(rows[0]) == len(_FIELDS) + 1 and rows[0][0].strip() in _NAMES:
                recognized = True
                for text, (_, key, unit, maximum) in zip(rows[0][1:], _FIELDS):
                    try:
                        value = float(text.strip())
                    except ValueError:
                        continue
                    if math.isfinite(value) and value >= 0 and (maximum is None or value <= maximum):
                        metrics[key] = ResourceValue(value, ResourceValueSource.MEASURED, unit)
        except (OSError, subprocess.SubprocessError, csv.Error):
            pass
    return {
        "device": "nvidia-gb10" if recognized else None,
        "scope": "device_wide_not_process_attributed",
        "source": "nvidia-smi",
        "captured_at_monotonic": clock(),
        "sampling_duration_seconds": max(0.0, clock() - started),
        "metrics": {key: {"value": value.value, "source": value.source.value, "unit": value.unit}
                    for key, value in metrics.items()},
    }
