"""Per-job native timings and sampled host resource observations.

Native loading counters are cumulative operation durations, not exclusive SSD
wait time. Samples are host-wide except native-process RSS, which is not the
same as GPU allocations or physical footprint.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from .resource_observation import _observer_for_platform
from .resources_macos import read_process_rss

MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_SAMPLES = 2048
PHASES = {
    "get_learned_condition completed": "text_encoding",
    "sampling completed": "diffusion",
    "decoding audio latent completed": "audio_vae",
    "decode_first_stage completed": "video_vae",
    "generate_video completed": "total",
}
LOAD = re.compile(r"loading tensors completed, taking ([\d.]+)s \(read: ([\d.]+)s")
TIMING = re.compile(r"completed(?:, taking| in) ([\d.]+)s")


def parse_native_log(log: str) -> dict:
    phases: dict[str, float] = {}
    loading = {}
    phase = "text_encoding"
    generations = 0
    for line in log.splitlines():
        if "generate_video completed in" in line:
            generations += 1
        if "generate_video " in line and "completed" not in line:
            phase = "diffusion"
        elif "ltx_audio_vae build" in line:
            phase = "audio_vae"
        elif "ltx_video_vae build" in line:
            phase = "video_vae"
        match = LOAD.search(line)
        if match:
            bucket = loading.setdefault(phase, {"operations": 0, "loading_seconds": 0.0, "read_seconds": 0.0})
            bucket["operations"] += 1
            bucket["loading_seconds"] += float(match[1])
            bucket["read_seconds"] += float(match[2])
        for marker, key in PHASES.items():
            if marker in line:
                elapsed = TIMING.search(line)
                if elapsed:
                    phases[key] = float(elapsed[1])
                break
    for bucket in loading.values():
        for key in ("loading_seconds", "read_seconds"):
            bucket[key] = round(bucket[key], 3)
    if generations > 1:
        return {"status": "ambiguous", "reason": "Multiple completed generations in the log slice."}
    return {"status": "complete" if generations == 1 else "partial",
            "phase_seconds": phases, "tensor_loading": loading,
            "timing_source": "native_log", "loading_scope": "cumulative_native_operations_not_physical_ssd_io"}


def begin_capture(log_path: Path) -> dict | None:
    try:
        info = log_path.stat()
    except OSError:
        return None
    return {"device": info.st_dev, "inode": info.st_ino, "offset": info.st_size,
            "started_monotonic": time.monotonic(), "samples": []}


def sample_capture(capture: dict, pid: int | None) -> None:
    samples = capture["samples"]
    elapsed = time.monotonic() - capture["started_monotonic"]
    if len(samples) >= MAX_SAMPLES or (samples and elapsed - samples[-1]["elapsed_seconds"] < 5):
        return
    try:
        snapshot = _observer_for_platform().snapshot()
        sample = {"elapsed_seconds": round(elapsed, 2)}
        for key in ("available_memory_bytes", "compressed_physical_bytes", "swap_used_bytes"):
            sample[key] = getattr(snapshot, key).value
        sample["native_rss_bytes"] = read_process_rss(pid).value if snapshot.platform == "darwin" and pid else None
        samples.append(sample)
    except (OSError, ValueError):
        return


def finish_capture(capture: dict, log_path: Path, folder: Path) -> dict:
    report = {"status": "unavailable", "reason": "Native log was rotated, truncated or unavailable."}
    try:
        with log_path.open("rb") as stream:
            import os
            info = os.fstat(stream.fileno())
            if (info.st_dev, info.st_ino) == (capture["device"], capture["inode"]) and info.st_size >= capture["offset"]:
                stream.seek(capture["offset"])
                data = stream.read(MAX_LOG_BYTES + 1)
                if len(data) <= MAX_LOG_BYTES:
                    output = folder / "runtime.log"
                    output.write_bytes(data)
                    output.chmod(0o600)
                    report = parse_native_log(data.decode("utf-8", errors="replace"))
                else:
                    report["reason"] = "Native log slice exceeds capture limit."
    except OSError:
        pass
    samples = capture["samples"]
    report["samples"] = samples
    report["sample_count"] = len(samples)
    report["resource_scope"] = "sampled_host_memory_and_native_rss_not_gpu_or_physical_footprint"
    for key, op, name in (
        ("available_memory_bytes", min, "min_available_memory_bytes"),
        ("compressed_physical_bytes", max, "max_compressed_physical_bytes"),
        ("swap_used_bytes", max, "max_swap_used_bytes"),
        ("native_rss_bytes", max, "max_native_rss_bytes"),
    ):
        values = [sample[key] for sample in samples if sample.get(key) is not None]
        report[name] = op(values) if values else None
    return report
