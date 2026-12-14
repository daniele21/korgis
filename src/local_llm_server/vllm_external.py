"""Explicit, non-owning loopback vLLM adapter. No CUDA dependencies."""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Any, Iterator
from urllib.parse import urlsplit

_MAX_JSON = 16 * 1024 * 1024
_MAX_SSE_LINE = 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate_endpoint(value: Any, *, public_port: int) -> str:
    """Only numeric IPv4 loopback; no credentials, redirects or proxies."""
    if not isinstance(value, str) or not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}/v1", value):
        raise ValueError("vLLM endpoint must be http://127.0.0.1:PORT/v1")
    try:
        port = urlsplit(value).port
    except ValueError:
        raise ValueError("Invalid vLLM endpoint port") from None
    if not port or port == public_port:
        raise ValueError("vLLM endpoint requires a distinct private port")
    return value


class VLLMExternalEngine:
    backend = "vllm_external"
    execution_isolation = "external_http"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.base_url = validate_endpoint(cfg.get("vllm_base_url"), public_port=int(cfg.get("port", 1235)))
        self.model_id = str(cfg.get("vllm_model_id") or cfg["model_id"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,255}", self.model_id):
            raise ValueError("vLLM requires a safe, explicit served model ID")
        self.timeout = float(cfg.get("timeout") or 1200)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("vLLM timeout must be positive and finite")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self._api_key = os.getenv("LOCAL_LLM_VLLM_API_KEY")
        self._closed = False
        self.backend_version: str | None = None
        self._verify_model()
        # /version is optional. Unknown is not a fabricated version.
        try:
            version = self._get_json("/version", root=True).get("version")
            if isinstance(version, str) and re.fullmatch(r"[0-9][0-9A-Za-z.+_-]{0,63}", version):
                self.backend_version = version
        except RuntimeError:
            pass

    def _open(self, path: str, *, payload: dict[str, Any] | None = None, root: bool = False):
        if self._closed:
            raise RuntimeError("vLLM attachment is closed")
        url = (self.base_url[:-3] if root else self.base_url) + path
        headers = {"Accept": "application/json, text/event-stream"}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        data = None
        if payload is not None:
            data = json.dumps(payload, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            return self._opener.open(request, timeout=self.timeout if payload is not None else min(10, self.timeout))
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            raise RuntimeError(f"vLLM endpoint returned HTTP {code}") from None
        except (OSError, urllib.error.URLError):
            raise RuntimeError("vLLM endpoint unavailable") from None

    @staticmethod
    def _decode(raw: bytes) -> dict[str, Any]:
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError):
            raise RuntimeError("Invalid vLLM response JSON") from None
        if not isinstance(value, dict) or "error" in value:
            raise RuntimeError("Invalid or failed vLLM response")
        return value

    def _get_json(self, path: str, *, root: bool = False, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._open(path, root=root, payload=payload) as response:
            raw = response.read(_MAX_JSON + 1)
        if len(raw) > _MAX_JSON:
            raise RuntimeError("vLLM JSON response exceeds limit")
        return self._decode(raw)

    def _verify_model(self) -> None:
        # A healthy HTTP listener alone does not establish model identity.
        with self._open("/health", root=True):
            pass
        models = self._get_json("/models").get("data")
        if not isinstance(models, list) or not any(
            isinstance(item, dict) and item.get("id") == self.model_id for item in models
        ):
            raise RuntimeError("Expected served model is not advertised by vLLM")

    def _prepare(self, payload: dict[str, Any], *, stream: bool) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("vLLM attachment is closed")
        self._verify_model()
        kwargs = dict(payload)
        kwargs["model"] = self.model_id
        kwargs["stream"] = stream
        kwargs.pop("show_thinking", None)
        if "repeat_penalty" in kwargs:
            kwargs["repetition_penalty"] = kwargs.pop("repeat_penalty")
        if kwargs.get("top_k") == 0:
            kwargs["top_k"] = -1
        thinking = kwargs.pop("enable_thinking", None)
        if thinking is not None:
            kwargs["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def _check_response(self, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("model") != self.model_id:
            raise RuntimeError("Unexpected vLLM response model identity")
        choices = value.get("choices")
        if not isinstance(choices, list):
            raise RuntimeError("Invalid vLLM choices")
        for choice in choices:
            if not isinstance(choice, dict):
                raise RuntimeError("Invalid vLLM choice")
            # Normalize current and older vLLM reasoning field variants.
            for field in ("message", "delta"):
                part = choice.get(field)
                if isinstance(part, dict) and "reasoning" in part:
                    part.setdefault("reasoning_content", part.pop("reasoning"))
        return value

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        value = self._get_json("/chat/completions", payload=self._prepare(payload, stream=False))
        return self._check_response(value)

    def stream(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        kwargs = self._prepare(payload, stream=True)
        with self._open("/chat/completions", payload=kwargs) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise RuntimeError("vLLM did not return an SSE stream")
            while True:
                line = response.readline(_MAX_SSE_LINE + 1)
                if not line:
                    raise RuntimeError("vLLM SSE ended without terminal marker")
                if len(line) > _MAX_SSE_LINE:
                    raise RuntimeError("vLLM SSE line exceeds limit")
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                yield self._check_response(self._decode(data))

    def close(self) -> None:
        # Detach only. Never terminate the externally owned process/container.
        self._closed = True

    shutdown = close
