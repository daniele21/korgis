"""Bounded loopback use of a Qwen4 worker with ordinary staged admission."""
from __future__ import annotations

import argparse
from concurrent.futures import Future
import functools
import http.client
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

from .artifact_identity import ArtifactVerificationReceipt
from .artifact_verification import ArtifactVerificationStore
from .qwen4_allocation_replay import ACTIVE_HTTP_ELEVATED_FRACTION, execute, preflight_window
from .qwen4_candidate_preflight import _MODEL_ID, candidate_identity
from .qwen4_guarded_loader import run_load_protocol
from .qwen4_native_qualification import _MANIFEST
from .resource_manager import ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver

_ALIAS = "qwen4-streaming-1g"
QWEN4_REGISTRY_KEY = "qwen4-35b-a3b-ud-q4km"
_MAX_RESPONSE = 65536
_CONTENT = {"day": "Tuesday"}
_REQUEST = {
    "model": _ALIAS,
    "messages": [{"role": "user", "content": (
        "The east wing reopened on Tuesday. Which day did it reopen? "
        "Return a JSON object with just the key day."
    )}],
    "temperature": 0,
    "max_tokens": 64,
    "stream": False,
    "response_format": {"type": "json_schema", "json_schema": {
        "name": "day", "strict": True,
        "schema": {"type": "object", "properties": {"day": {"type": "string"}},
                   "required": ["day"], "additionalProperties": False},
    }},
}


def validate_response(payload: dict, *, model_alias: str = _ALIAS) -> dict:
    try:
        choice, = payload["choices"]
        answer = json.loads(choice["message"]["content"])
        usage = payload["usage"]
        prompt = usage["prompt_tokens"]
        generated = usage["completion_tokens"]
        if (payload["model"] != model_alias or answer != _CONTENT
                or choice["finish_reason"] != "stop"
                or type(prompt) is not int or not 1 <= prompt <= 4096
                or type(generated) is not int or not 1 <= generated <= 64):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("guarded_http_invalid_completion") from None
    return {"status_code": 200, "output_contract_passed": True,
            "prompt_tokens": prompt, "completion_tokens": generated}


class HTTPTrial:
    completion_timeout = 30
    total_timeout = 180
    scope = "one_loopback_request_under_transient_admission"
    records_completion = True

    def __init__(self, *, port: int = 0, model_alias: str = _ALIAS) -> None:
        self.requested_port = port
        self.model_alias = model_alias
        self.port = None
        self.key = secrets.token_urlsafe(32)
        self.future = Future()
        self.thread = None

    def command(self, binary: Path, model: Path, scratch: str, env: dict) -> list[str]:
        with socket.socket() as reservation:
            try:
                reservation.bind(("127.0.0.1", self.requested_port))
            except OSError:
                raise ValueError("guarded_http_port_unavailable") from None
            self.port = reservation.getsockname()[1]
        key_file = Path(scratch) / "key"
        key_file.touch(mode=0o600)
        key_file.write_text(self.key+"\n", encoding="ascii")
        env.update(KORGIS_QWEN_GUARDED_HTTP="1", KORGIS_QWEN_FILE_ONLY="1",
                   KORGIS_QWEN_PLE_PREAD="1", KORGIS_QWEN_PLE_FILE_ONLY="1",
                   KORGIS_QWEN_IO_PIPELINE="1", KORGIS_QWEN_IO_WORKERS="2")
        return [str(binary), "--model", str(model), "--alias", self.model_alias,
                "--host", "127.0.0.1", "--port", str(self.port),
                "--api-key-file", str(key_file), "--offline", "--no-mmproj",
                "--ctx-size", "4096", "--batch-size", "32", "--ubatch-size", "8",
                "--parallel", "1", "--fit", "off", "--no-warmup", "--reasoning", "off",
                "--jinja", "--load-mode", "mmap", "--lazy-mode", "on", "--cpu-moe",
                "--no-repack", "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0",
                "--flash-attn", "on"]

    def _request(self, method: str, path: str, *, payload=None, timeout: float) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            body = json.dumps(payload) if payload is not None else None
            connection.request(method, path, body=body, headers={
                "Authorization": "Bearer "+self.key, "Content-Type": "application/json",
            })
            response = connection.getresponse()
            data = response.read(_MAX_RESPONSE+1)
            if len(data) > _MAX_RESPONSE:
                raise ValueError("guarded_http_response_cap")
            return response.status, data
        finally:
            connection.close()

    def _call(self) -> None:
        try:
            # The native worker publishes readiness just after its final
            # context ACK. Health polling never sends user content.
            for _ in range(20):
                status, _ = self._request("GET", "/health", timeout=1)
                if status == 200:
                    break
                time.sleep(.1)
            else:
                raise ValueError("guarded_http_health_timeout")
            self.future.set_result(self.exercise())
        except Exception as exc:
            # A client failure must notify the supervision loop immediately.
            reason = str(exc) if isinstance(exc, ValueError) else ""
            self.future.set_exception(ValueError(
                reason if re.fullmatch(r"guarded_http_[a-z0-9_]+", reason)
                else "guarded_http_transport_failure"))

    def exercise(self) -> dict:
        start = time.monotonic()
        status, data = self._request("POST", "/v1/chat/completions",
                                     payload=dict(_REQUEST, model=self.model_alias), timeout=24)
        if status != 200:
            raise ValueError("guarded_http_completion_rejected")
        evidence = validate_response(json.loads(data), model_alias=self.model_alias)
        evidence["elapsed_seconds"] = time.monotonic()-start
        return evidence

    def start(self) -> None:
        self.thread = threading.Thread(target=self._call, daemon=True)
        self.thread.start()

    def done(self) -> bool:
        return self.future.done()

    def result(self) -> dict:
        return self.future.result()

    def cancelled_before_ready(self) -> bool:
        return False

    def closed(self) -> bool:
        if self.thread is not None:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                return False
        if self.port is None:
            return True
        with socket.socket() as listener:
            listener.settimeout(.3)
            return listener.connect_ex(("127.0.0.1", self.port)) != 0


class HTTPSession(HTTPTrial):
    """Keep the authenticated listener available under the same native guard."""

    scope = "bounded_loopback_session_under_transient_admission"
    records_completion = False

    def __init__(self, *, port: int, duration: int, curl_config: Path, model_alias: str = _ALIAS) -> None:
        super().__init__(port=port, model_alias=model_alias)
        if not 1 <= port <= 65535 or not 1 <= duration <= 1800:
            raise ValueError("guarded_http_invalid_session_limits")
        self.duration = duration
        self.completion_timeout = duration + 20
        self.total_timeout = duration + 180
        self.curl_config = curl_config
        self.ready = threading.Event()
        self.stop_requested = threading.Event()
        self.config_created = False

    def cancelled_before_ready(self) -> bool:
        return self.stop_requested.is_set() and not self.ready.is_set()

    def request_stop(self, *_signal_args) -> None:
        self.stop_requested.set()

    def command(self, binary: Path, model: Path, scratch: str, env: dict) -> list[str]:
        if self.curl_config.exists() or self.curl_config.is_symlink():
            raise ValueError("guarded_http_curl_config_exists")
        return super().command(binary, model, scratch, env)

    def exercise(self) -> dict:
        if self.stop_requested.is_set():
            raise ValueError("guarded_http_session_cancelled")
        fd = os.open(self.curl_config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.config_created = True
        with os.fdopen(fd, "w", encoding="ascii") as config:
            config.write(f'header = "Authorization: Bearer {self.key}"\n')
        self.ready.set()
        base_url = f"http://127.0.0.1:{self.port}/v1"
        print(f"Qwen4 ready at {base_url} for {self.duration}s. Press Ctrl-C to stop.",
              file=sys.stderr, flush=True)
        print("curl --config "
              f"{shlex.quote(str(self.curl_config))} {base_url}/models", file=sys.stderr, flush=True)
        stopped = self.stop_requested.wait(self.duration)
        return {"session_ready": True, "stop": "operator_stop" if stopped else "duration_elapsed"}

    def closed(self) -> bool:
        if self.thread is not None:
            self.stop_requested.set()
        try:
            return super().closed()
        finally:
            if self.config_created:
                self.curl_config.unlink(missing_ok=True)


def probe(root: Path, model_path: Path, *, source: str, tree: str,
          trial: HTTPTrial | None = None) -> dict:
    trial = trial if trial is not None else HTTPTrial()
    report = {
        "schema": "korgis-qwen4-supervised-http-v1", "status": "blocked",
        "scope": trial.scope,
        "reason": "not_checked", "inference_exercised": False, "serving_authorized": False,
        "identity": None, "model_manifest_sha256": None, "observation": None,
        "profile": {"context_tokens": 4096, "batch_tokens": 32, "ubatch_tokens": 8,
                    "parallel": 1, "cache_mib": 1024, "io_workers": 2, "thinking": False},
    }
    if isinstance(trial, HTTPSession):
        report["profile"]["active_derived_pressure_fraction"] = ACTIVE_HTTP_ELEVATED_FRACTION
    try:
        if trial.cancelled_before_ready():
            raise ValueError("guarded_http_session_cancelled")
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("apple_silicon_required")
        report["identity"] = candidate_identity(root, source, expected_tree=tree)
        if report["identity"].get("guarded_http") is not True:
            raise ValueError("guarded_http_artifact_required")
        receipt = ArtifactVerificationStore().valid_for_file(_MODEL_ID, model_path)
        if receipt is None or receipt.sha256 != _MANIFEST or len(receipt.shards) != 2:
            raise ValueError("verified_qwen4_bundle_required")
        report["model_manifest_sha256"] = receipt.sha256
        settings = ResourcePolicySettings.from_environment()
        if settings.host_memory_guard_enabled is False:
            raise ValueError("live_host_guard_required")
        observer = MacOSResourceObserver()
        manager = ResourceManager(settings.budget, host_observer=observer)
        report["shadow_preflight"] = preflight_window(observer, manager)
        if report["shadow_preflight"]["assessment"] != "eligible_for_existing_bounded_probe":
            raise ValueError("guarded_http_host_preflight_refused")
        report["observation"] = observed = execute(
            (root / "bin/llama-server-qwen4-experimental").resolve(), model_path.resolve(),
            observer=observer, manager=manager, reserve=max(4*1024**3, settings.headroom_bytes),
            protocol=functools.partial(run_load_protocol, http_trial=trial),
            command_builder=trial.command, stabilize_normal=True,
            total_timeout=trial.total_timeout, cancelled=trial.cancelled_before_ready,
            http_ready=trial.ready.is_set if isinstance(trial, HTTPSession) else None,
        )
        report["inference_exercised"] = trial.records_completion and observed.get("http") is not None
        if not receipt.matches_file():
            raise ValueError("bundle_changed_during_guarded_http")
        report.update(status=observed["status"], reason=observed["reason"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        reason = str(exc)
        report["reason"] = reason if re.fullmatch(r"[a-z0-9_]+", reason) else "guarded_http_unavailable"
    finally:
        report["listener_closed"] = trial.closed()
        if not report["listener_closed"]:
            report.update(status="blocked", reason="guarded_http_cleanup_unconfirmed")
    return report


def probe_with_quiet_wait(root: Path, model: Path, *, source: str, tree: str,
                          trial: HTTPTrial | None, wait_seconds: int) -> dict:
    deadline = time.monotonic() + wait_seconds
    while True:
        result = probe(root, model, source=source, tree=tree, trial=trial)
        remaining = deadline - time.monotonic()
        preflight_reason = result.get("shadow_preflight", {}).get("reason")
        if (remaining <= 0 or result["reason"] != "guarded_http_host_preflight_refused"
                or result.get("observation") is not None
                or preflight_reason not in ("paging_or_swap_growth_observed", "compressor_growth_observed")):
            return result
        time.sleep(min(2, remaining))


def run_http_probe(root: Path, model: Path, *, source: str, tree: str,
                   trial: HTTPTrial | None, wait_seconds: int) -> dict:
    handlers = {}
    if isinstance(trial, HTTPSession):
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, trial.request_stop)
    try:
        return probe_with_quiet_wait(root, model, source=source, tree=tree,
                                     trial=trial, wait_seconds=wait_seconds)
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


def verify_session_bundle(model: Path) -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("apple_silicon_required")
    store = ArtifactVerificationStore()
    existing = store.valid_for_file(_MODEL_ID, model)
    if existing is not None and existing.sha256 == _MANIFEST and len(existing.shards) == 2:
        return
    print("Verifying both local Qwen4 shards.", file=sys.stderr, flush=True)
    receipt = ArtifactVerificationReceipt.for_gguf_bundle(_MODEL_ID, model, avoid_cache=True)
    if receipt.sha256 != _MANIFEST or len(receipt.shards) != 2 or not receipt.matches_file(model):
        raise ValueError("unexpected_qwen4_bundle_manifest")
    store.save(receipt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-tree", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--confirm-single-loopback-request", action="store_true")
    mode.add_argument("--listen-seconds", type=int, help="Keep a guarded loopback session open, at most 1800 seconds")
    parser.add_argument("--port", type=int)
    parser.add_argument("--curl-config", type=Path, help="New owner-only curl config for session authentication")
    parser.add_argument("--wait-for-quiet-seconds", type=int, default=0,
                        help="Briefly resample paging or compression before any worker starts")
    args = parser.parse_args()
    if not 0 <= args.wait_for_quiet_seconds <= 60:
        parser.error("--wait-for-quiet-seconds must be between 0 and 60")
    trial = None
    if args.listen_seconds is not None:
        if not 1 <= args.listen_seconds <= 1800 or args.curl_config is None:
            parser.error("--listen-seconds requires 1–1800 seconds and --curl-config")
        if args.port is not None and not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        trial = HTTPSession(port=args.port or 1236, duration=args.listen_seconds,
                            curl_config=args.curl_config.expanduser().absolute())
    elif args.port is not None or args.curl_config is not None:
        parser.error("--port and --curl-config require --listen-seconds")
    evidence = run_http_probe(
        args.candidate_dir, args.model_path, source=args.expected_source, tree=args.expected_tree,
        trial=trial, wait_seconds=args.wait_for_quiet_seconds,
    )
    print(json.dumps(evidence, sort_keys=True))
    return 0 if evidence["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
