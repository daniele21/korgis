"""Per-job native timings and sampled host resource observations.

Native loading counters are cumulative operation durations, not exclusive SSD
wait time. Samples are host-wide except native-process RSS, which is not the
same as GPU allocations or physical footprint.
"""
from __future__ import annotations

import plistlib
import re
import subprocess
import time
from pathlib import Path

from .resource_observation import _observer_for_platform
from .resources_macos import _parse_page_size, _parse_vm_stat_counters, read_process_rss
from .video_memory import summarize_phase_samples

MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_SAMPLES = 2048
LIVE_READ_BYTES = 256 * 1024
LIVE_PHASE_MARKERS = (
    ("get_learned_condition completed", "diffusion"),
    ("ltxav build", "diffusion"),
    ("ltx_audio_vae build", "audio_vae"),
    ("decoding audio latent completed", "video_vae"),
    ("ltx_video_vae build", "video_vae"),
    ("decode_first_stage completed", "saving"),
    ("generate_video completed in", "saving"),
)
LIVE_PHASE_ORDER = ("text_encoding", "diffusion", "audio_vae", "video_vae", "saving")
PHASES = {
    "get_learned_condition completed": "text_encoding",
    "sampling completed": "diffusion",
    "decoding audio latent completed": "audio_vae",
    "decode_first_stage completed": "video_vae",
    "generate_video completed": "total",
}
LOAD = re.compile(r"loading tensors completed, taking ([\d.]+)s \(read: ([\d.]+)s")
TIMING = re.compile(r"completed(?:, taking| in) ([\d.]+)s")
RELEASE = re.compile(
    r"model manager released (compute params|params backend buffers) "
    r"\(\s*([\d.]+) MB, (\d+) tensors, (\d+) blocks(?:, (RAM|VRAM))?\) from ([^\r\n]+?)(?: ---|$)"
)


def parse_native_log(log: str) -> dict:
    phases: dict[str, float] = {}
    loading = {}
    releases = {}
    phase = "text_encoding"
    generations = 0
    starts = 0
    for line in log.splitlines():
        if "generate_video completed in" in line:
            generations += 1
        if re.search(r"generate_video \d+x\d+x\d+", line):
            starts += 1
            phase = "diffusion"
        elif "ltx_audio_vae build" in line:
            phase = "audio_vae"
        elif "ltx_video_vae build" in line:
            phase = "video_vae"
        released = RELEASE.search(line)
        if released:
            # Native source labels binary MiB as MB. These are cumulative
            # released buffer sizes, not net physical RAM returned to macOS.
            key = "compute" if released[1] == "compute params" else "parameter_storage"
            bucket = releases.setdefault(phase, {}).setdefault(key, {
                "events": 0, "reported_released_mib": 0.0, "tensors": 0, "blocks": 0,
            })
            bucket["events"] += 1
            bucket["reported_released_mib"] += float(released[2])
            bucket["tensors"] += int(released[3])
            bucket["blocks"] += int(released[4])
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
    for kinds in releases.values():
        for bucket in kinds.values():
            bucket["reported_released_mib"] = round(bucket["reported_released_mib"], 2)
    if generations > 1 or starts > 1:
        return {"status": "ambiguous", "reason": "Multiple generations in the log slice."}
    return {"status": "complete" if generations == 1 else "partial",
            "phase_seconds": phases, "tensor_loading": loading,
            "timing_source": "native_log", "loading_scope": "cumulative_native_operations_not_physical_ssd_io",
            "native_buffer_releases": releases or None,
            "native_release_scope": "cumulative_log_events_by_last_phase_marker_not_net_reclaimed_ram"}


def parse_gpu_utilization(raw: bytes) -> float | None:
    """Best-effort driver statistic; do not aggregate ambiguous multi-GPU data."""
    try:
        entries = plistlib.loads(raw)
    except (ValueError, TypeError, plistlib.InvalidFileException, OverflowError):
        return None
    if not isinstance(entries, list):
        return None
    values = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        stats = entry.get("PerformanceStatistics")
        if not isinstance(stats, dict):
            continue
        v = stats.get("Device Utilization %")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 100:
            values.append(float(v))
    return values[0] if len(values) == 1 else None


def parse_swap_counters(raw: str) -> dict:
    page_size = _parse_page_size(raw)
    counts = _parse_vm_stat_counters(raw)
    result = {}
    for key, name in (("Swapins", "swapin_bytes"), ("Swapouts", "swapout_bytes")):
        v = counts.get(key)
        result[name] = v * page_size if page_size and v is not None and v >= 0 else None
    return result


def macos_counters() -> dict:
    result = {"gpu_utilization_pct": None, "swapin_bytes": None, "swapout_bytes": None}
    try:
        raw = subprocess.check_output(("/usr/sbin/ioreg", "-a", "-r", "-d", "1", "-c", "AGXAccelerator"),
                                      timeout=2, stderr=subprocess.DEVNULL)
        result["gpu_utilization_pct"] = parse_gpu_utilization(raw)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        raw = subprocess.check_output(("vm_stat",), timeout=2, text=True, stderr=subprocess.DEVNULL)
        result.update(parse_swap_counters(raw))
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def begin_capture(log_path: Path) -> dict | None:
    try:
        info = log_path.stat()
    except OSError:
        return None
    return {"device": info.st_dev, "inode": info.st_ino, "offset": info.st_size,
            "started_monotonic": time.monotonic(), "samples": [],
            "live_offset": info.st_size, "live_fragment": b"", "live_phase": None}


def update_live_phase(capture: dict, log_path: Path) -> dict | None:
    """Incrementally read the exclusively attributed slice; no total ETA."""
    import os

    try:
        with log_path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if ((info.st_dev, info.st_ino) != (capture["device"], capture["inode"])
                    or info.st_size < capture["live_offset"]):
                capture["live_phase"] = None
                return None
            stream.seek(capture["live_offset"])
            chunk = stream.read(LIVE_READ_BYTES)
            capture["live_offset"] = stream.tell()
    except OSError:
        capture["live_phase"] = None
        return None
    joined = capture["live_fragment"] + chunk
    lines = joined.split(b"\n")
    capture["live_fragment"] = lines.pop()[-8192:]
    phase = capture.get("live_phase")
    for raw in lines:
        line = raw.decode("utf-8", errors="replace")
        candidate = None
        if "get_learned_condition" in line and "completed" not in line:
            candidate = "text_encoding"
        for marker, value in LIVE_PHASE_MARKERS:
            if marker in line:
                candidate = value
        if candidate is not None and (phase is None or LIVE_PHASE_ORDER.index(candidate) >= LIVE_PHASE_ORDER.index(phase)):
            phase = candidate
    capture["live_phase"] = phase
    return {"phase": phase, "source": "exclusive_native_log"} if phase is not None else None


def sample_capture(capture: dict, pid: int | None) -> None:
    samples = capture["samples"]
    elapsed = time.monotonic() - capture["started_monotonic"]
    if len(samples) >= MAX_SAMPLES or (samples and elapsed - samples[-1]["elapsed_seconds"] < 5):
        return
    try:
        snapshot = _observer_for_platform().snapshot()
        sample = {"elapsed_seconds": round(elapsed, 2), "observed_phase": capture.get("live_phase")}
        for key in ("available_memory_bytes", "compressed_physical_bytes", "swap_used_bytes"):
            sample[key] = getattr(snapshot, key).value
        sample["native_rss_bytes"] = read_process_rss(pid).value if snapshot.platform == "darwin" and pid else None
        if snapshot.platform == "darwin":
            sample.update(macos_counters())
        for key in ("swapin_bytes", "swapout_bytes"):
            prior = samples[-1] if samples else {}
            now, before = sample.get(key), prior.get(key)
            dt = sample["elapsed_seconds"] - prior.get("elapsed_seconds", sample["elapsed_seconds"])
            sample[key + "_per_second"] = round((now - before) / dt, 1) if (
                now is not None and before is not None and now >= before and dt > 0) else None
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
    report["phase_resources"] = summarize_phase_samples(samples) if report["status"] in {"complete", "partial"} else None
    report["resource_scope"] = "sampled_host_memory_and_native_rss_not_gpu_or_physical_footprint"
    for key, op, name in (
        ("available_memory_bytes", min, "min_available_memory_bytes"),
        ("compressed_physical_bytes", max, "max_compressed_physical_bytes"),
        ("swap_used_bytes", max, "max_swap_used_bytes"),
        ("native_rss_bytes", max, "max_native_rss_bytes"),
    ):
        values = [sample[key] for sample in samples if sample.get(key) is not None]
        report[name] = op(values) if values else None
    gpu = [s["gpu_utilization_pct"] for s in samples if s.get("gpu_utilization_pct") is not None]
    report["sample_mean_gpu_utilization_pct"] = round(sum(gpu) / len(gpu), 2) if gpu else None
    report["gpu_samples"] = len(gpu)
    report["gpu_scope"] = "experimental_system_wide_driver_counter"
    for key in ("swapin_bytes", "swapout_bytes"):
        values = [s[key] for s in samples if s.get(key) is not None]
        report[key + "_delta"] = (values[-1] - values[0] if len(values) >= 2
                                  and all(a <= b for a, b in zip(values, values[1:])) else None)
    report["swap_scope"] = "system_wide_vm_stat_counters_over_sample_window_not_physical_ssd_total"
    return report


def import_historical_log(root: Path, job_id: str, log_path: Path) -> dict:
    """Explicit attribution by the operator; dimensions and duration cross-checks."""
    import json
    from datetime import datetime, timezone

    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Invalid job ID.")
    folder = root / job_id
    job_path = folder / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    if job["id"] != job_id or job["status"] != "completed" or not (folder / "video.webm").is_file():
        raise ValueError("Select an existing completed job with a saved video.")
    if job.get("performance", {}).get("status") == "complete":
        raise ValueError("Job already has a complete performance report.")
    with log_path.open("rb") as stream:
        raw = stream.read(MAX_LOG_BYTES + 1)
    if len(raw) > MAX_LOG_BYTES:
        raise ValueError("Log exceeds import limit.")
    log = raw.decode("utf-8", errors="replace")
    report = parse_native_log(log)
    if report["status"] != "complete":
        raise ValueError("Log must contain exactly one completed generation.")
    matches = re.findall(r"generate_video (\d+)x(\d+)x(\d+)", log)
    expected = tuple(str(job["request"][key]) for key in ("width", "height", "video_frames"))
    if matches != [expected]:
        raise ValueError("Log resolution/frame count does not match the job.")
    started, completed = job.get("started"), job.get("completed")
    total = report["phase_seconds"]["total"]
    if not isinstance(started, (int, float)) or not isinstance(completed, (int, float)):
        raise ValueError("Job lacks native start/end timestamps.")
    wall = (completed - started) / 1000
    if wall <= 0 or abs(total - wall) > max(5, wall * .05):
        raise ValueError("Native log duration does not match the job timestamps.")
    report.update(timing_source="operator_imported_native_log", samples=[], sample_count=0,
                  resource_scope="historical_telemetry_not_recorded",
                  imported_at=datetime.now(timezone.utc).isoformat(),
                  attribution="operator_confirmed_dimensions_and_duration_cross_checked_not_proof_of_identity")
    log_output = folder / "runtime.log"
    log_output.write_bytes(raw)
    log_output.chmod(0o600)
    job["performance"] = report
    tmp = job_path.with_suffix(".import.tmp")
    tmp.write_text(json.dumps(job), encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(job_path)
    return report


def main():
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(description="Import an explicitly matched historical video job log. Stop Studio first.")
    parser.add_argument("--import-job", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--root", type=Path,
                        default=Path(os.getenv("KORGIS_VIDEO_STUDIO_DIR", "~/.local-llm/video-studio")))
    args = parser.parse_args()
    try:
        report = import_historical_log(args.root.expanduser(), args.import_job, args.log.expanduser())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
