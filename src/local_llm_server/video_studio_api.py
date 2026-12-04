"""Opt-in local LTX Video Studio adapter for an independently started sd-server.

Native execution/queue ownership stays with sd-server. Korgis records job
configuration and copies completed artifacts on observation. No arbitrary URLs,
paths or native commands are accepted from the browser.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import re
import threading
import tempfile
import time
import zipfile
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlsplit
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from fastapi import FastAPI, HTTPException, Request as APIRequest
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from .adaptive_memory import MemoryProfile, plan_memory
from .resource_observation import _observer_for_platform
from .video_runtime_control import VideoRuntimeControl
from .video_runtime import DEFAULT_ROOT, TextEncoder, artifact_paths
from .video_memory import describe_video_memory
from .video_benchmark import BenchmarkLab, BenchmarkRequest, benchmark_payload
from .video_performance import begin_capture, sample_capture, finish_capture, update_live_phase

MODEL = "ltx-2.5-distilled-gguf-q4"
SIGMAS = [1, .99375, .9875, .98125, .975, .909375, .725, .421875, 0]
TERMINAL = {"completed", "failed", "cancelled", "lost"}
MAX_RESPONSE = 96 * 1024 * 1024
NATIVE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
LOCAL_ID = re.compile(r"[a-f0-9]{32}")


class OrphanStopRequest(BaseModel):
    pid: int = Field(gt=1)


class RuntimeStartRequest(BaseModel):
    profile: MemoryProfile = "automatic"
    budget_gib: int | None = Field(default=None, ge=4, le=256)
    prefetch: bool | None = None
    force_low_memory: bool = False
    extended_flash_attention: bool = False
    vae_direct_convolution: bool = False
    residency_trace: bool = False
    text_encoder: TextEncoder = "bf16"


def require_loopback(request: APIRequest) -> None:
    local = {"127.0.0.1", "::1", "localhost"}
    if request.client is None or request.client.host not in local:
        raise HTTPException(403, "Managed runtime controls require a loopback client.")
    host = request.url.hostname
    origin = request.headers.get("origin")
    if host not in local:
        raise HTTPException(403, "Managed runtime controls require a loopback host.")
    if origin:
        parsed = urlsplit(origin)
        if parsed.scheme != request.url.scheme or parsed.netloc != request.url.netloc:
            raise HTTPException(403, "Cross-origin runtime control is forbidden.")


class VideoRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    width: int = Field(default=512, ge=256, le=768, multiple_of=32)
    height: int = Field(default=288, ge=256, le=768, multiple_of=32)
    video_frames: int = Field(default=33, ge=9, le=121)
    fps: Literal[24, 30] = 24
    seed: int = Field(default=42, ge=-1, le=2147483647)
    init_image: str | None = Field(default=None, max_length=12_000_000)
    preview: bool = False
    spatial_tiling: bool = True
    temporal_tiling: bool = True
    tile_size: Literal[128, 256, 384, 512, 768] = 256
    tile_overlap: float = Field(default=0.5, ge=0, le=0.5)


def native_payload(req: VideoRequest) -> dict:
    if not req.prompt.strip():
        raise ValueError("Prompt must not be blank.")
    if (req.video_frames - 1) % 8:
        raise ValueError("LTX frame count must be 8n + 1.")
    if req.width * req.height * req.video_frames > 512 * 320 * 121:
        raise ValueError("Requested pixel-frame budget exceeds the initial safety limit.")
    if req.init_image:
        prefix, sep, body = req.init_image.partition(",")
        if not sep or prefix not in {"data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"}:
            raise ValueError("Starting image must be PNG, JPEG or WebP.")
        try:
            base64.b64decode(body, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid starting image.") from exc
    return {
        "prompt": req.prompt.strip(), "width": req.width, "height": req.height,
        "video_frames": req.video_frames, "fps": req.fps, "seed": req.seed,
        "init_image": req.init_image,
        "sample_params": {
            "sample_method": "euler", "sample_steps": 8, "custom_sigmas": SIGMAS,
            "guidance": {"txt_cfg": 1.0, "img_cfg": 1.0},
        },
        "vae_tiling_params": {
            "enabled": req.spatial_tiling, "temporal_tiling": req.temporal_tiling,
            **({"tile_size_w": req.tile_size, "tile_size_h": req.tile_size,
                "target_overlap": req.tile_overlap} if req.spatial_tiling else {}),
        },
        "preview": "proj" if req.preview else "none", "preview_interval": 2,
        "output_format": "webm",
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class NativeVideo:
    def __init__(self, port: int):
        if not 1 <= port <= 65535:
            raise ValueError("Invalid native video port")
        self.base = f"http://127.0.0.1:{port}"
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def call(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=15) as response:
                raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise HTTPException(502, "Native response exceeds local safety limit.")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("Expected object")
            return result
        except HTTPError as exc:
            if exc.code in (404, 410):
                raise HTTPException(exc.code, "Native job or endpoint unavailable.") from exc
            raise HTTPException(502, f"Native server returned HTTP {exc.code}.") from exc
        except (URLError, OSError, ValueError) as exc:
            raise HTTPException(503, "Native video server unavailable or invalid response.") from exc

    def capabilities(self) -> dict:
        return self.call("/sdcpp/v1/capabilities")


class VideoStore:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()

    def path(self, job_id: str) -> Path:
        if not LOCAL_ID.fullmatch(job_id):
            raise HTTPException(404, "Video job not found.")
        return self.root / job_id

    def save(self, job: dict) -> None:
        folder = self.path(job["id"])
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = folder / "job.tmp"
        tmp.write_text(json.dumps(job), encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(folder / "job.json")

    def get(self, job_id: str) -> dict:
        try:
            return json.loads((self.path(job_id) / "job.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise HTTPException(404, "Video job not found.") from exc

    def list(self) -> list:
        records = []
        for path in self.root.glob("*/job.json"):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(records, key=lambda x: x["created"], reverse=True)


def public_job(job: dict) -> dict:
    result = {k: v for k, v in job.items() if k not in {"native_id", "request", "preview"}}
    result["request"] = {k: v for k, v in job["request"].items() if k != "init_image"}
    result["has_starting_image"] = bool(job["request"].get("init_image"))
    if job.get("preview"):
        result["preview"] = job["preview"]
    if job.get("performance"):
        result["performance"] = {k: v for k, v in job["performance"].items() if k != "samples"}
    return result


def observe(store: VideoStore, native: NativeVideo, job: dict) -> dict:
    if job["status"] in TERMINAL:
        return job
    try:
        data = native.call("/sdcpp/v1/jobs/" + job["native_id"])
    except HTTPException as exc:
        if exc.status_code not in (404, 410):
            raise
        job.update(status="lost", error="Native job expired or server restarted before result was saved.")
        store.save(job)
        return job
    state = data.get("status")
    if state not in {"queued", "generating", "completed", "failed", "cancelled"}:
        raise HTTPException(502, "Unknown native job state.")
    for key in ("started", "completed", "queue_position", "error"):
        if key in data:
            job[key] = data[key]
    job["status"] = state
    preview = data.get("preview")
    if isinstance(preview, dict):
        job["preview"] = {key: preview[key] for key in ("step", "total_steps", "pass") if key in preview}
    if state == "completed":
        result = data.get("result") or {}
        try:
            if result.get("output_format") != "webm":
                raise ValueError("Unexpected output format")
            video = base64.b64decode(result["b64_json"], validate=True)
            if not video.startswith(b"\x1a\x45\xdf\xa3"):
                raise ValueError("Invalid WebM container")
            path = store.path(job["id"]) / "video.webm"
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(video)
            tmp.chmod(0o600)
            tmp.replace(path)
            job["result"] = {k: result.get(k) for k in ("fps", "frame_count", "mime_type")}
        except (KeyError, ValueError, OSError) as exc:
            job.update(status="failed", error=f"Could not save native video: {exc}")
    store.save(job)
    return job


def install_video_studio_api(application: FastAPI) -> FastAPI:
    if getattr(application.state, "video_studio_installed", False):
        return application
    application.state.video_studio_installed = True
    managed = os.getenv("KORGIS_VIDEO_STUDIO_MANAGED") == "1"
    enabled = os.getenv("KORGIS_VIDEO_STUDIO_PORT") or ("8095" if managed else None)
    native = NativeVideo(int(enabled)) if enabled else None
    store = VideoStore(Path(os.getenv("KORGIS_VIDEO_STUDIO_DIR", "~/.local-llm/video-studio")).expanduser())
    control = VideoRuntimeControl(int(enabled or 8095), store.root, enabled=managed)
    application.state.video_runtime_control = control
    lab = BenchmarkLab(store.root)
    captures: dict[str, dict] = {}
    stopping = threading.Event()
    previous_lifespan = application.router.lifespan_context

    def observe_job(job):
        capture = captures.get(job["id"])
        if capture is not None:
            # Tag each sample with the most recently observed native marker.
            update_live_phase(capture, control.log_path)
            process = control.process
            sample_capture(capture, process.pid if process is not None else None)
        updated = observe(store, engine(), job)
        if updated["status"] == "generating" and capture is not None:
            phase = update_live_phase(capture, control.log_path)
            if phase != updated.get("live_phase"):
                updated["live_phase"] = phase
                store.save(updated)
        if updated["status"] in TERMINAL and capture is not None:
            updated.pop("live_phase", None)
            updated["performance"] = finish_capture(capture, control.log_path, store.path(job["id"]))
            captures.pop(job["id"], None)
            store.save(updated)
        return updated

    def collect():
        while not stopping.wait(2):
            if native is None:
                continue
            with store.lock:
                if managed:
                    control.snapshot()
                for job in store.list():
                    if stopping.is_set():
                        return
                    if job["status"] not in TERMINAL:
                        try:
                            observe_job(job)
                        except (HTTPException, OSError, ValueError):
                            # A temporary outage is not a terminal job state.
                            continue
                if managed and lab.busy and not stopping.is_set():
                    lab.tick(control=control, get_job=store.get,
                             submit=lambda payload: submit_job(VideoRequest(**payload), benchmark=True),
                             request_cancel=cancel_job, validate_ready=validate_ready)

    @asynccontextmanager
    async def lifespan(app):
        async with previous_lifespan(app) as state:
            stopping.clear()
            if managed:
                lab.recover()
            worker = None
            if native is not None:
                worker = threading.Thread(target=collect, name="video-collector", daemon=True)
                worker.start()
            try:
                yield state
            finally:
                stopping.set()
                # Stop the owned runtime before waiting for a blocked native poll.
                # shutdown() also prevents a late request from spawning a new child.
                try:
                    control.shutdown()
                finally:
                    if worker is not None:
                        worker.join(timeout=5)
                    if managed and (worker is None or not worker.is_alive()):
                        lab.interrupt()

    application.router.lifespan_context = lifespan

    if managed:
        @application.middleware("http")
        async def local_video_only(request: APIRequest, call_next):
            if request.url.path.startswith("/api/v1/video-studio/"):
                try:
                    require_loopback(request)
                except HTTPException as exc:
                    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
            return await call_next(request)

    @application.get("/api/v1/video-studio/runtime", tags=["Video Studio"])
    def runtime(request: APIRequest):
        if not managed:
            return {"enabled": False, "owned": False, "status": "external" if enabled else "disabled"}
        require_loopback(request)
        with store.lock:
            result = control.snapshot()
            ui_port = os.getenv("KORGIS_VIDEO_UI_PORT")
            if ui_port and ui_port.isdecimal() and 1 <= int(ui_port) <= 65535:
                result["studio_url"] = f"http://127.0.0.1:{int(ui_port)}/"
            return result

    @application.post("/api/v1/video-studio/runtime/start", status_code=202, tags=["Video Studio"])
    def start_runtime(payload: RuntimeStartRequest, request: APIRequest):
        require_loopback(request)
        with store.lock:
            if lab.busy:
                raise HTTPException(409, "Performance Lab owns the runtime until the suite finishes.")
            if stopping.is_set() or getattr(application.state, "shutdown", False):
                raise HTTPException(503, "Video Studio is shutting down.")
            if any(j["status"] not in TERMINAL for j in store.list()):
                raise HTTPException(409, "Unfinished jobs exist. Recover or cancel them before starting a new runtime.")
            manager = getattr(application.state, "runtime_manager", None)
            if manager is not None and manager.list():
                raise HTTPException(409, "Unload other resident models in Models & Runtimes before starting video.")
            try:
                return control.start(payload.profile, payload.budget_gib, payload.prefetch,
                                     force_low_memory=payload.force_low_memory,
                                     extended_flash_attention=payload.extended_flash_attention,
                                     vae_direct_convolution=payload.vae_direct_convolution,
                                     residency_trace=payload.residency_trace, text_encoder=payload.text_encoder)
            except (OSError, ValueError) as exc:
                raise HTTPException(409, str(exc)) from exc

    @application.post("/api/v1/video-studio/runtime/stop", tags=["Video Studio"])
    def stop_runtime(request: APIRequest):
        require_loopback(request)
        with store.lock:
            if lab.busy:
                raise HTTPException(409, "Cancel the benchmark suite before stopping its runtime.")
            if not control.snapshot()["owned"]:
                raise HTTPException(409, "No owned runtime to stop. External processes are not managed.")
            if any(j["status"] not in TERMINAL for j in store.list()):
                raise HTTPException(409, "Wait for active jobs to finish or cancel them first.")
            control.close()
            return control.snapshot()

    @application.post("/api/v1/video-studio/runtime/stop-orphan", tags=["Video Studio"])
    def stop_orphan(payload: OrphanStopRequest, request: APIRequest):
        require_loopback(request)
        with store.lock:
            if lab.busy or stopping.is_set():
                raise HTTPException(409, "Benchmark or shutdown is in progress.")
            if any(j["status"] not in TERMINAL for j in store.list()):
                raise HTTPException(409, "Unfinished jobs exist; inspect the native process manually before stopping it.")
            try:
                return control.stop_orphan(payload.pid)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc

    @application.post("/api/v1/video-studio/runtime/recover", tags=["Video Studio"])
    def recover_runtime(request: APIRequest):
        require_loopback(request)
        with store.lock:
            if lab.busy:
                raise HTTPException(409, "A benchmark suite is active.")
            if not managed or control.snapshot()["owned"] or control.port_open():
                raise HTTPException(409, "Recovery is allowed only with a stopped managed runtime.")
            lost = 0
            for job in store.list():
                if job["status"] not in TERMINAL:
                    job.update(status="lost", error="Unfinished job released after runtime interruption.")
                    store.save(job)
                    lost += 1
            return {"lost_jobs": lost}

    @application.get("/api/v1/video-studio/runtime/logs", tags=["Video Studio"])
    def runtime_logs(request: APIRequest):
        require_loopback(request)
        if not managed:
            raise HTTPException(409, "Managed runtime logs are unavailable.")
        return {"text": control.logs()}

    def engine() -> NativeVideo:
        if native is None:
            raise HTTPException(503, "Set KORGIS_VIDEO_STUDIO_PORT=8095 and start the dedicated local LTX sd-server.")
        return native

    @application.get("/api/v1/video-studio/capabilities", tags=["Video Studio"])
    def capabilities():
        if native is None:
            return {"ready": False, "reason": "Dedicated video runtime is not configured."}
        if managed and not control.port_open():
            return {"ready": False, "reason": "Managed runtime is not listening yet."}
        try:
            caps = native.capabilities()
        except HTTPException as exc:
            return {"ready": False, "reason": str(exc.detail)}
        ready = "vid_gen" in caps.get("supported_modes", []) and "webm" in caps.get("output_formats_by_mode", {}).get("vid_gen", [])
        return {"ready": ready, "model": MODEL, "mode": "external", "preview_modes": caps.get("preview_modes", []),
                "reason": None if ready else "Native runtime does not advertise video/WebM. Load LTX-2.5."}

    @application.get("/api/v1/video-studio/memory-plan", tags=["Video Studio"])
    def memory_plan(profile: MemoryProfile = "automatic", budget_gib: int | None = None,
                    prefetch: bool | None = None, force_low_memory: bool = False,
                    extended_flash_attention: bool = False, vae_direct_convolution: bool = False,
                    residency_trace: bool = False, text_encoder: TextEncoder = "bf16"):
        try:
            plan = plan_memory(_observer_for_platform().snapshot(), profile, budget_gib, prefetch,
                               force_low_memory=force_low_memory,
                               extended_flash_attention=extended_flash_attention,
                               vae_direct_convolution=vae_direct_convolution, residency_trace=residency_trace)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        result = {**plan.public(), "text_encoder": text_encoder}
        result["memory_diagnostics"] = describe_video_memory(
            Path(os.getenv("KORGIS_VIDEO_MODEL_DIR", DEFAULT_ROOT)).expanduser(), result)
        return result

    @application.get("/api/v1/video-studio/jobs", tags=["Video Studio"])
    def jobs():
        with store.lock:
            return {"jobs": [public_job(job) for job in store.list()]}

    def validate_ready():
        if not capabilities()["ready"]:
            raise ValueError("Native runtime does not advertise video/WebM capability.")

    def submit_job(req: VideoRequest, *, benchmark=False):
        try:
            payload = native_payload(req)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        adapter = engine()
        caps = adapter.capabilities()
        if "vid_gen" not in caps.get("supported_modes", []) or "webm" not in caps.get("output_formats_by_mode", {}).get("vid_gen", []):
            raise HTTPException(409, "Load a dedicated LTX video runtime with WebM support.")
        if req.preview and "proj" not in caps.get("preview_modes", []):
            raise HTTPException(422, "Native projected previews are not supported.")
        with store.lock:
            if stopping.is_set():
                raise HTTPException(503, "Video Studio is shutting down.")
            if lab.busy and not benchmark:
                raise HTTPException(409, "Performance Lab is running; manual generation is locked.")
            if managed and not control.snapshot()["owned"]:
                raise HTTPException(409, "Start the owned runtime in Video Studio first.")
            # Native logs have no reliable job ID. Only attribute an exclusive slice.
            concurrent = [j for j in store.list() if j["status"] not in TERMINAL]
            for previous in concurrent:
                if captures.pop(previous["id"], None) is not None:
                    previous.pop("live_phase", None)
                    previous["performance"] = {"status": "unavailable", "reason": "Overlapping queued jobs prevent reliable log attribution."}
                    store.save(previous)
            capture = begin_capture(control.log_path) if managed and not concurrent else None
            data = adapter.call("/sdcpp/v1/vid_gen", payload)
            upstream = data.get("id", "")
            if not isinstance(upstream, str) or not NATIVE_ID.fullmatch(upstream):
                raise HTTPException(502, "Invalid native job identifier.")
            job = {"id": uuid.uuid4().hex, "native_id": upstream, "model": MODEL,
                   "request": req.model_dump(), "status": "queued", "created": int(time.time() * 1000),
                   "started": None, "completed": None, "queue_position": None,
                   "result": None, "error": None, "cancel_requested": False,
                   "startup_plan": control.plan if managed else None}
            if capture is not None:
                captures[job["id"]] = capture
            elif managed:
                job["performance"] = {"status": "unavailable", "reason": "No exclusive native log capture."}
            store.save(job)
            return public_job(job)

    @application.post("/api/v1/video-studio/jobs", status_code=202, tags=["Video Studio"])
    def submit(req: VideoRequest):
        return submit_job(req)

    @application.get("/api/v1/video-studio/jobs/{job_id}", tags=["Video Studio"])
    def detail(job_id: str):
        with store.lock:
            job = store.get(job_id)
            if job["status"] not in TERMINAL:
                job = observe_job(job)
            return public_job(job)

    def cancel_job(job):
        if job["status"] not in TERMINAL:
            data = engine().call("/sdcpp/v1/jobs/" + job["native_id"] + "/cancel", {})
            job["cancel_requested"] = bool(data.get("cancel_requested", True))
            store.save(job)
        return public_job(job)

    @application.post("/api/v1/video-studio/jobs/{job_id}/cancel", tags=["Video Studio"])
    def cancel(job_id: str):
        with store.lock:
            if lab.busy:
                raise HTTPException(409, "Cancel the benchmark suite from Performance Lab.")
            return cancel_job(store.get(job_id))

    @application.get("/api/v1/video-studio/jobs/{job_id}/content", tags=["Video Studio"])
    def content(job_id: str):
        with store.lock:
            job = store.get(job_id)
            path = store.path(job_id) / "video.webm"
            if job["status"] != "completed" or not path.is_file():
                raise HTTPException(404, "Video is not available.")
            return FileResponse(path, media_type="video/webm")

    @application.get("/api/v1/video-studio/benchmarks", tags=["Video Studio"])
    def benchmarks(request: APIRequest):
        require_loopback(request)
        with store.lock:
            return {"suites": lab.history(), "busy": lab.busy, "enabled": managed}

    @application.post("/api/v1/video-studio/benchmarks", status_code=202, tags=["Video Studio"])
    def start_benchmark(req: BenchmarkRequest, request: APIRequest):
        require_loopback(request)
        with store.lock:
            if not managed or not control.supported() or stopping.is_set():
                raise HTTPException(409, "Performance Lab requires the managed Apple Silicon runtime.")
            if lab.busy or control.snapshot()["owned"] or control.port_open():
                raise HTTPException(409, "Stop the runtime before starting a cold benchmark suite.")
            if any(j["status"] not in TERMINAL for j in store.list()):
                raise HTTPException(409, "Finish or recover existing jobs first.")
            manager = getattr(application.state, "runtime_manager", None)
            if manager is not None and manager.list():
                raise HTTPException(409, "Unload other Korgis models first.")
            source = store.get(req.source_job_id)
            if source["status"] != "completed" or source["request"]["seed"] < 0:
                raise HTTPException(422, "Select a completed job with a fixed seed.")
            if req.force_low_memory and any(c.profile != "low-memory" or c.prefetch for c in req.cases):
                raise HTTPException(422, "Forced suites require low-memory placement and disabled prefetch.")
            model_dir = Path(os.getenv("KORGIS_VIDEO_MODEL_DIR", DEFAULT_ROOT)).expanduser()
            for case in req.cases:
                try:
                    native_payload(VideoRequest(**benchmark_payload(source["request"], case.model_dump())))
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                if case.text_encoder == "q8_0":
                    path = model_dir / artifact_paths(case.text_encoder)["--llm"]
                    try:
                        with path.open("rb") as stream:
                            valid = stream.read(4) == b"GGUF"
                    except OSError:
                        valid = False
                    if not valid:
                        raise HTTPException(422, "Install the converted Q8_0 LTX encoder before running this suite.")
            return lab.create(req)

    @application.post("/api/v1/video-studio/benchmarks/cancel", tags=["Video Studio"])
    def cancel_benchmark(request: APIRequest):
        require_loopback(request)
        with store.lock:
            try:
                return lab.cancel()
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc

    @application.get("/api/v1/video-studio/jobs/{job_id}/report", tags=["Video Studio"])
    def performance_report(job_id: str, request: APIRequest):
        require_loopback(request)
        with store.lock:
            job = store.get(job_id)
            data = public_job(job)
            data["performance"] = job.get("performance")
            return data

    @application.get("/api/v1/video-studio/jobs/{job_id}/log", tags=["Video Studio"])
    def performance_log(job_id: str, request: APIRequest):
        require_loopback(request)
        with store.lock:
            path = store.path(job_id) / "runtime.log"
            if not path.is_file():
                raise HTTPException(404, "No attributed native log for this job.")
            return FileResponse(path, media_type="text/plain", filename=job_id + ".log")

    @application.get("/api/v1/video-studio/jobs/{job_id}/export", tags=["Video Studio"])
    def export_job(job_id: str, request: APIRequest):
        require_loopback(request)
        with store.lock:
            job = store.get(job_id)
            if job["status"] not in TERMINAL:
                raise HTTPException(409, "Wait until the job finishes before exporting.")
            folder = store.path(job_id)
            fd, name = tempfile.mkstemp(prefix="korgis-video-", suffix=".zip")
            os.close(fd)
            output = Path(name)
            try:
                with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for member in ("job.json", "runtime.log"):
                        if (folder / member).is_file():
                            archive.write(folder / member, member)
                    if (folder / "video.webm").is_file():
                        archive.write(folder / "video.webm", "video.webm", compress_type=zipfile.ZIP_STORED)
            except Exception:
                output.unlink(missing_ok=True)
                raise
            return FileResponse(output, media_type="application/zip", filename=f"ltx-benchmark-{job_id}.zip",
                                background=BackgroundTask(output.unlink, missing_ok=True))

    return application
