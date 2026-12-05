"""Public path-free runtime identity contract for external evaluators.

The endpoint is intentionally separate from dynamic ``/status`` telemetry. It
exposes stable model/runtime/config/hardware identity known by the serving
process while preserving unknown values instead of inferring them from paths or
filenames.
"""
from __future__ import annotations

from importlib import metadata
from typing import Any, Mapping

from fastapi import APIRouter, FastAPI, Request

from .artifact_verification import verified_receipt_for_config
from .gguf_artifacts import is_numbered_gguf
from .runtime_evidence import attached_runtime_identity
from .runtime_identity import (
    BackendIdentity,
    local_hardware_profile,
    resolved_config_digest,
    resolved_config_payload,
)
from .runtime_identity_capture import resolve_backend_identity, resolve_verified_artifact_identity

LOCAL_LLM_IDENTITY_PROTOCOL_VERSION = "local-llm-identity-v1"

router = APIRouter()


@router.get("/v1/runtime/identity", tags=["System"])
def get_runtime_identity(request: Request) -> dict[str, object]:
    """Return identity for resident runtimes without private paths or content."""
    manager = request.app.state.runtime_manager
    runtimes = manager.list()
    return {
        "protocol_version": LOCAL_LLM_IDENTITY_PROTOCOL_VERSION,
        "server": {
            "name": "local-llm-server",
            "version": _server_version(),
        },
        "default_model": manager.default_model,
        "models": {
            runtime.key: _runtime_identity_payload(runtime)
            for runtime in runtimes
        },
    }


def install_identity_api(application: FastAPI) -> FastAPI:
    """Install the public identity route exactly once on the supported stack."""
    if getattr(application.state, "identity_api_installed", False):
        return application
    application.include_router(router)
    application.state.identity_api_installed = True
    return application


def _runtime_identity_payload(runtime: Any) -> dict[str, object]:
    cfg: Mapping[str, Any] = getattr(runtime, "cfg", {})
    resolved_backend = resolve_backend_identity(runtime)
    if resolved_backend is None:
        resolved_backend = BackendIdentity(
            name=str(cfg.get("backend") or getattr(runtime.engine, "backend", "unknown")),
            implementation=runtime.engine.__class__.__name__,
        )

    snapshot = attached_runtime_identity(runtime)
    artifact = resolve_verified_artifact_identity(runtime)
    sha256 = artifact.sha256 if artifact is not None else None
    size_bytes = artifact.size_bytes if artifact is not None else None
    split = is_numbered_gguf(str(cfg.get("model_path") or ""))
    receipt = verified_receipt_for_config(cfg) if split and sha256 is not None else None
    if sha256 is None:
        snapshot = None
    elif split and (receipt is None or receipt.sha256 != sha256):
        sha256, size_bytes, snapshot = None, None, None
    elif snapshot is not None and snapshot.payload.get("artifact_key") != artifact.stable_key():
        # A re-verified replacement cannot inherit the old resident identity.
        sha256, size_bytes, snapshot, receipt = None, None, None, None
    revision = _optional_text(cfg.get("artifact_revision"))
    quantization = _optional_text(cfg.get("quantization"))
    total_memory_bytes = _positive_int_or_none(cfg.get("hardware_total_memory_bytes"))
    accelerator = _optional_text(cfg.get("hardware_accelerator"))
    hardware = local_hardware_profile(
        total_memory_bytes=total_memory_bytes,
        accelerator=accelerator,
    )

    artifact_key: object | None = None
    if snapshot is not None:
        artifact_key = snapshot.payload.get("artifact_key")

    return {
        "model": {
            "id": str(getattr(runtime, "model_id", None) or cfg.get("model_id") or runtime.key),
            "revision": revision,
            "artifact_digest": f"sha256:{sha256}" if sha256 is not None else None,
            "artifact_key": artifact_key,
            "quantization": quantization,
            "verification": "verified" if sha256 is not None else "available_unverified",
            **({"artifact_size_bytes": size_bytes} if size_bytes is not None else {}),
            **({"artifact_digest_kind": "gguf-numbered-shards-v1",
                "shard_count": len(receipt.shards)} if receipt is not None and sha256 is not None else {}),
        },
        "runtime": {
            "name": resolved_backend.name,
            "version": resolved_backend.version,
            "implementation": resolved_backend.implementation,
            "config_digest": resolved_config_digest(cfg),
            "config": resolved_config_payload(cfg),
            "fingerprint": snapshot.fingerprint if snapshot is not None else None,
            "captured_at": snapshot.captured_at if snapshot is not None else None,
            "evidence_grade": "verified" if snapshot is not None else "partial",
        },
        "hardware": hardware.stable_payload(),
    }


def _server_version() -> str:
    try:
        return metadata.version("local-llm-server")
    except metadata.PackageNotFoundError:
        return "unknown"


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _positive_int_or_none(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None
