"""Persisted, sequential, cold-runtime video benchmarks.

The caller serializes tick and mutations with the existing VideoStore lock.
The job collector drives this state machine; there is no second runtime owner.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .adaptive_memory import MemoryProfile
from .video_runtime import TextEncoder

ACTIVE = {"pending", "starting", "running", "cancelling"}
TERMINAL = {"completed", "failed", "cancelled", "lost"}
Workload = Literal["reference", "fast_draft", "long_clip", "higher_resolution"]
WORKLOADS = {
    "fast_draft": {"width": 384, "height": 256, "video_frames": 17},
    "long_clip": {"width": 512, "height": 288, "video_frames": 65},
    "higher_resolution": {"width": 768, "height": 448, "video_frames": 33},
}


def benchmark_payload(source: dict, config: dict) -> dict:
    workload = config.get("workload", "reference")
    overrides = WORKLOADS[workload] if workload != "reference" else {}
    if overrides and source.get("init_image"):
        raise ValueError("Workload frontier trials require a text-to-video reference.")
    return {**source, **overrides, "preview": False, **{k: config[k] for k in (
        "spatial_tiling", "temporal_tiling", "tile_size", "tile_overlap")}}


class BenchmarkCase(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    profile: MemoryProfile = "low-memory"
    budget_gib: int = Field(ge=4, le=22)
    prefetch: bool = False
    extended_flash_attention: bool = False
    vae_direct_convolution: bool = False
    text_encoder: TextEncoder = "bf16"
    workload: Workload = "reference"
    spatial_tiling: bool = True
    temporal_tiling: bool = True
    tile_size: Literal[128, 256, 384, 512, 768] = 256
    tile_overlap: float = Field(default=.5, ge=0, le=.5)


class BenchmarkRequest(BaseModel):
    source_job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    cases: list[BenchmarkCase] = Field(min_length=1, max_length=12)
    force_low_memory: bool = False


class BenchmarkLab:
    def __init__(self, root: Path):
        self.root = root / "_benchmarks"
        self.current: dict | None = None

    def save(self, suite: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.root / (suite["id"] + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(suite), encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(path)

    def history(self) -> list:
        records = []
        for p in self.root.glob("*.json"):
            try:
                records.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(records, key=lambda x: x["created"], reverse=True)

    def recover(self) -> None:
        # Never resume a costly experiment automatically after process restart.
        for suite in self.history():
            if suite["status"] in ACTIVE:
                suite.update(status="interrupted", error="Studio restarted; suite was not resumed.")
                self.save(suite)

    @property
    def busy(self) -> bool:
        return self.current is not None and self.current["status"] in ACTIVE

    def create(self, req: BenchmarkRequest) -> dict:
        if self.busy:
            raise ValueError("A benchmark is already running.")
        suite = {"id": uuid.uuid4().hex, "source_job_id": req.source_job_id,
                 "created": int(time.time() * 1000), "status": "pending", "index": 0,
                 "force_low_memory": req.force_low_memory, "cancel_requested": False,
                 "cases": [{"config": c.model_dump(), "status": "pending", "job_id": None} for c in req.cases],
                 "error": None}
        self.save(suite)
        self.current = suite
        return suite

    def cancel(self) -> dict:
        if not self.busy:
            raise ValueError("No active benchmark.")
        suite = self.current
        suite["cancel_requested"] = True
        self.save(suite)
        return suite

    def interrupt(self) -> None:
        if self.busy:
            self.current.update(status="interrupted", error="Studio shut down.")
            self.save(self.current)

    def tick(self, *, control, get_job, submit, request_cancel, validate_ready) -> None:
        if not self.busy:
            return
        suite = self.current
        case = suite["cases"][suite["index"]]
        try:
            if suite["cancel_requested"]:
                if case["job_id"]:
                    job = get_job(case["job_id"])
                    if job["status"] not in TERMINAL and control.snapshot()["owned"]:
                        if not job.get("cancel_requested"):
                            request_cancel(job)
                        suite["status"] = "cancelling"
                        self.save(suite)
                        return
                control.close()
                case["status"] = "cancelled"
                suite["status"] = "cancelled"
            elif suite["status"] == "pending":
                config = case["config"]
                control.start(config["profile"], config["budget_gib"], config["prefetch"],
                              force_low_memory=suite["force_low_memory"],
                              extended_flash_attention=config.get("extended_flash_attention", False),
                              vae_direct_convolution=config.get("vae_direct_convolution", False),
                              text_encoder=config.get("text_encoder", "bf16"))
                case["status"] = suite["status"] = "starting"
            elif suite["status"] == "starting":
                state = control.snapshot()
                if not state["owned"]:
                    raise ValueError(state.get("error") or "Owned runtime stopped during startup.")
                if state["status"] != "listening":
                    return
                validate_ready()
                source = get_job(suite["source_job_id"])["request"]
                config = case["config"]
                payload = benchmark_payload(source, config)
                job = submit(payload)
                case.update(status="running", job_id=job["id"])
                suite["status"] = "running"
            elif suite["status"] == "running":
                job = get_job(case["job_id"])
                if job["status"] not in TERMINAL:
                    if not control.snapshot()["owned"]:
                        raise ValueError("Owned runtime exited before job completion; recover the interrupted job.")
                    return
                case["status"] = job["status"]
                case["error"] = job.get("error")
                control.close()
                # Stop on failure rather than automatically stress a distressed host.
                if job["status"] != "completed":
                    suite.update(status="failed", error=job.get("error") or "Benchmark case did not complete.")
                elif suite["index"] + 1 == len(suite["cases"]):
                    suite["status"] = "completed"
                else:
                    suite["index"] += 1
                    suite["status"] = "pending"
        except Exception as exc:
            case.update(status="failed", error=str(getattr(exc, "detail", exc)))
            suite.update(status="failed", error=case["error"])
            try:
                control.close()
            except (OSError, ValueError) as close_error:
                suite["error"] += f"; shutdown failed: {close_error}"
        self.save(suite)
