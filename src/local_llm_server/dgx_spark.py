"""Read-only DGX Spark GB10 qualification; never loads a model."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Callable

from .resources import StandardLibraryResourceObserver

Runner = Callable[[tuple[str, ...]], str]


def _run(args: tuple[str, ...]) -> str:
    result = subprocess.run(
        args, check=True, capture_output=True, text=True, timeout=15
    )
    return result.stdout + "\n" + result.stderr


def probe_gb10(*, runner: Runner = _run) -> dict[str, str] | None:
    """Identify one GB10 on Linux ARM64 without exposing device IDs or paths."""
    if platform.system() != "Linux" or platform.machine().lower() not in {"aarch64", "arm64"}:
        return None
    try:
        raw = runner(("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader,nounits"))
        rows = list(csv.reader(raw.strip().splitlines(), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError, csv.Error):
        return None
    if len(rows) != 1 or len(rows[0]) != 2:
        return None
    name, driver = (part.strip() for part in rows[0])
    if name not in {"NVIDIA GB10", "NVIDIA GB10 Grace Blackwell Superchip"}:
        return None
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", driver):
        return None
    return {"accelerator": "nvidia-gb10", "driver_version": driver, "memory_architecture": "unified"}


def preflight(binary: Path, *, runner: Runner = _run) -> dict[str, object]:
    hardware = probe_gb10(runner=runner)
    snapshot = StandardLibraryResourceObserver().snapshot()
    total = snapshot.total_memory_bytes.value
    available = snapshot.available_memory_bytes.value
    cuda_device_visible = False
    if hardware is not None and binary.is_absolute() and binary.is_file():
        try:
            output = runner((str(binary), "--list-devices"))
            cuda_device_visible = bool(re.search(r"(?im)^\s*CUDA\d+:\s+.*\bGB10\b", output))
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "schema_version": 1,
        "hardware": hardware,
        "total_memory_bytes": total,
        "available_memory_bytes": available,
        "swap_used_bytes": snapshot.swap_used_bytes.value,
        "cuda_device_visible": cuda_device_visible,
        "preflight_passed": bool(hardware and cuda_device_visible and total and available),
        "load_authorized": False,
        "representative_inference_validated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-server", required=True, type=Path)
    args = parser.parse_args()
    report = preflight(args.llama_server.expanduser())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["preflight_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
