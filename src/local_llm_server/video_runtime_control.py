"""Opt-in ownership of one dedicated local Apple Silicon video subprocess."""
from __future__ import annotations

import errno
import os
import platform
import socket
import subprocess
import threading
import time
from pathlib import Path

from .adaptive_memory import MemoryProfile, plan_memory
from .resource_observation import _observer_for_platform
from .stable_diffusion_cpp_compat import resolve_sd_server_binary
from .video_runtime import DEFAULT_ROOT, TextEncoder, launch_command
from .video_runtime_receipt import RuntimeReceipt


class VideoRuntimeControl:
    def __init__(self, port: int, root: Path, *, enabled: bool = False):
        self.port = port
        self.root = root
        self.enabled = enabled
        self.process: subprocess.Popen | None = None
        self.plan: dict | None = None
        self.started: float | None = None
        self.error: str | None = None
        self.log_path = root / "runtime.log"
        self.receipt = RuntimeReceipt(root / "runtime-owner.json", port)
        self._receipt_warning: str | None = None
        self._lock = threading.RLock()
        self._shutting_down = False

    def port_open(self) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=.25):
                return True
        except OSError:
            return False

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> dict:
        if self.process is not None:
            code = self.process.poll()
            if code is not None:
                self.error = f"Owned runtime exited (code {code}). See runtime logs."
                self.receipt.clear(self.process.pid)
                self.process = None
                self.plan = None
            elif self.started is not None and time.monotonic() - self.started > 300 and not self.port_open():
                self.close()
                self.error = "Runtime did not open its port within 300 seconds."
        owned = self.process is not None
        listening = self.port_open()
        status = ("listening" if listening else "starting") if owned else (
            "external" if listening else "failed" if self.error else "stopped"
        )
        return {
            "enabled": self.enabled, "owned": owned, "status": status, "port": self.port,
            "startup_plan": self.plan if owned else None,
            "error": self.error, "platform_supported": self.supported(),
            "recoverable_orphan_pid": self.receipt.orphan_pid() if status == "external" and self.enabled else None,
            "ownership_warning": self._receipt_warning,
        }

    def check_port_available(self) -> None:
        # Match ordinary TCP server restart semantics: closed connections can
        # remain in TIME_WAIT after a completed cold trial. Never use
        # SO_REUSEPORT, which could share a live listening port.
        if self.port_open():
            raise ValueError(f"Native port {self.port} has an active listener. Stop it before starting.")
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", self.port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise ValueError(
                    f"Native port {self.port} is still reserved. Check for an existing "
                    "listener or retry after the previous runtime has released the port."
                ) from exc
            raise

    @staticmethod
    def supported() -> bool:
        return platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")

    def start(self, profile: MemoryProfile, budget_gib: int | None, prefetch: bool | None,
              *, force_low_memory: bool = False, extended_flash_attention: bool = False,
              vae_direct_convolution: bool = False, residency_trace: bool = False,
              text_encoder: TextEncoder = "bf16") -> dict:
        with self._lock:
            if self._shutting_down:
                raise ValueError("Video runtime owner is shutting down.")
            return self._start(profile, budget_gib, prefetch, force_low_memory=force_low_memory,
                               extended_flash_attention=extended_flash_attention,
                               vae_direct_convolution=vae_direct_convolution, residency_trace=residency_trace,
                               text_encoder=text_encoder)

    def _start(self, profile: MemoryProfile, budget_gib: int | None, prefetch: bool | None,
               *, force_low_memory: bool, extended_flash_attention: bool,
               vae_direct_convolution: bool, residency_trace: bool, text_encoder: TextEncoder) -> dict:
        if not self.enabled or not self.supported():
            raise ValueError("Managed video runtime is disabled or unsupported. Enable it on Apple Silicon.")
        state = self.snapshot()
        if state["owned"] or state["status"] == "external":
            raise ValueError("Stop the existing video runtime first; external processes are never terminated by Korgis.")
        plan = plan_memory(_observer_for_platform().snapshot(), profile, budget_gib, prefetch,
                           force_low_memory=force_low_memory,
                           extended_flash_attention=extended_flash_attention,
                           vae_direct_convolution=vae_direct_convolution, residency_trace=residency_trace)
        if not plan.force_low_memory and (plan.available_gib is None or plan.budget_gib > int(plan.available_gib) - plan.headroom_gib):
            observed = "unavailable" if plan.available_gib is None else f"{plan.available_gib:.1f} GiB (host estimate)"
            raise ValueError(
                f"Available memory: {observed}. Requested backend budget {plan.budget_gib} GiB "
                f"plus {plan.headroom_gib} GiB headroom requires {plan.budget_gib + plan.headroom_gib} GiB. "
                "Unload other models or lower the budget, then retry."
            )
        binary = resolve_sd_server_binary({})
        model_dir = Path(os.getenv("KORGIS_VIDEO_MODEL_DIR", DEFAULT_ROOT)).expanduser()
        command = launch_command(binary, model_dir, self.port, plan, text_encoder=text_encoder)
        public_plan = {**plan.public(), "text_encoder": text_encoder}
        # Inventory is an explicit diagnostic via /memory-plan, never part of
        # runtime admission or process spawn. Large metadata reads must not
        # hold the runtime/store locks or delay Start anyway.
        self.check_port_available()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.log_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as stream:
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                            stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=False)
        self._receipt_warning = None if self.receipt.record(self.process.pid) else (
            "Runtime ownership could not be persisted; orphan recovery may require manual cleanup.")
        self.plan = public_plan
        self.started = time.monotonic()
        self.error = None
        return self.snapshot()

    def stop_orphan(self, expected_pid: int) -> dict:
        with self._lock:
            if not self.enabled or not self.supported() or self._shutting_down or self.process is not None:
                raise ValueError("Orphan recovery requires a stopped managed runtime owner.")
            self.receipt.stop_orphan(expected_pid)
            self.error = None
            return self.snapshot()

    def shutdown(self) -> None:
        with self._lock:
            self._shutting_down = True
            self.close()

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        if process is not None and process.poll() is not None:
            self.receipt.clear(process.pid)
        self.process = None
        self.plan = None
        self.started = None

    def logs(self) -> str:
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(max(0, self.log_path.stat().st_size - 32768))
                return stream.read(32768).decode("utf-8", errors="replace")
        except OSError:
            return ""
