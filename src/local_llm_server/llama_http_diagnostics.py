"""Opt-in local diagnostics for llama-server HTTP failures.

Never add a native error body to API exceptions, runtime identity, or shared
logs. An operator can explicitly enable a bounded stderr-only capture for
local troubleshooting; the native body may contain sensitive text.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Iterator

DEBUG_ENV = "LOCAL_LLM_DEBUG_LLAMA_HTTP_ERRORS"
MAX_BODY_BYTES = 4096


def _debug_error(exc: urllib.error.HTTPError) -> None:
    if os.environ.get(DEBUG_ENV) != "1":
        return
    try:
        # Read at most one extra byte to indicate truncation. JSON encoding
        # escapes control characters so native text cannot inject terminal lines.
        raw = exc.read(MAX_BODY_BYTES + 1)
        body = raw[:MAX_BODY_BYTES].decode("utf-8", errors="replace")
        print(
            "LLAMA_NATIVE_HTTP_ERROR "
            + json.dumps({"status": exc.code, "body": body,
                          "truncated": len(raw) > MAX_BODY_BYTES}),
            file=sys.stderr, flush=True,
        )
    except Exception:  # diagnostics must not mask the upstream HTTP error
        pass


@contextmanager
def open_llama_response(
    request: urllib.request.Request, *, timeout: float,
) -> Iterator[Any]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            yield response
    except urllib.error.HTTPError as exc:
        _debug_error(exc)
        raise
