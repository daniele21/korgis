"""One loopback completion on a Qwen4 worker with ordinary staged admission."""
from __future__ import annotations

import argparse
from concurrent.futures import Future
import functools
import http.client
import json
from pathlib import Path
import platform
import re
import secrets
import socket
import subprocess
import threading
import time

from .artifact_verification import ArtifactVerificationStore
from .qwen4_allocation_replay import execute, preflight_window
from .qwen4_candidate_preflight import _MODEL_ID, candidate_identity
from .qwen4_guarded_loader import run_load_protocol
from .qwen4_native_qualification import _MANIFEST
from .resource_manager import ResourceManager
from .resource_policy import ResourcePolicySettings
from .resources_macos import MacOSResourceObserver

_ALIAS = "qwen4-streaming-1g"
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


def validate_response(payload: dict) -> dict:
    try:
        choice, = payload["choices"]
        answer = json.loads(choice["message"]["content"])
        usage = payload["usage"]
        prompt = usage["prompt_tokens"]
        generated = usage["completion_tokens"]
        if (payload["model"] != _ALIAS or answer != _CONTENT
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

    def __init__(self) -> None:
        self.port = None
        self.key = secrets.token_urlsafe(32)
        self.future = Future()
        self.thread = None

    def command(self, binary: Path, model: Path, scratch: str, env: dict) -> list[str]:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        key_file = Path(scratch) / "key"
        key_file.touch(mode=0o600)
        key_file.write_text(self.key+"\n", encoding="ascii")
        env.update(KORGIS_QWEN_GUARDED_HTTP="1", KORGIS_QWEN_FILE_ONLY="1",
                   KORGIS_QWEN_PLE_PREAD="1", KORGIS_QWEN_PLE_FILE_ONLY="1",
                   KORGIS_QWEN_IO_PIPELINE="1", KORGIS_QWEN_IO_WORKERS="2")
        return [str(binary), "--model", str(model), "--alias", _ALIAS,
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
                                     payload=_REQUEST, timeout=24)
        if status != 200:
            raise ValueError("guarded_http_completion_rejected")
        evidence = validate_response(json.loads(data))
        evidence["elapsed_seconds"] = time.monotonic()-start
        return evidence

    def start(self) -> None:
        self.thread = threading.Thread(target=self._call, daemon=True)
        self.thread.start()

    def done(self) -> bool:
        return self.future.done()

    def result(self) -> dict:
        return self.future.result()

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


def probe(root: Path, model_path: Path, *, source: str, tree: str,
          trial: HTTPTrial | None = None) -> dict:
    report = {
        "schema": "korgis-qwen4-supervised-http-v1", "status": "blocked",
        "scope": "one_loopback_request_under_transient_admission",
        "reason": "not_checked", "inference_exercised": False, "serving_authorized": False,
        "identity": None, "model_manifest_sha256": None, "observation": None,
        "profile": {"context_tokens": 4096, "batch_tokens": 32, "ubatch_tokens": 8,
                    "parallel": 1, "cache_mib": 1024, "io_workers": 2, "thinking": False},
    }
    trial = trial if trial is not None else HTTPTrial()
    try:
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
        )
        report["inference_exercised"] = observed.get("http") is not None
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-tree", required=True)
    parser.add_argument("--confirm-single-loopback-request", action="store_true", required=True)
    args = parser.parse_args()
    evidence = probe(args.candidate_dir, args.model_path,
                     source=args.expected_source, tree=args.expected_tree)
    print(json.dumps(evidence, sort_keys=True))
    return 0 if evidence["status"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
