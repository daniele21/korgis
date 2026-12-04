"""Explicit v1.1.1 lazy tensor CLI policy; no resident-memory discount."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping

from .llama_server_v1_options import _read_help


def build_lazy_option_args(
    cfg: Mapping[str, Any], *, binary: Path | str, load_mode: str,
    help_runner: Callable[[str], str] | None = None,
) -> list[str]:
    # Pin the upstream default to off until the operator explicitly opts in.
    mode = cfg.get("llama_server_lazy_mode")
    if mode is None:
        mode = "off"
    if mode not in ("on", "auto", "off"):
        raise ValueError("llama_server_lazy_mode must be on, auto, or off")
    if os.getenv("LLAMA_ARG_LAZY_MODE") is not None:
        raise ValueError("Use Korgis lazy mode configuration, not LLAMA_ARG_LAZY_MODE")
    if mode != "off":
        if load_mode != "mmap":
            raise ValueError("lazy tensor loading requires explicit mmap load mode")
        if any(cfg.get(k) is not None for k in (
            "llama_server_moe_stream_cache_gib", "llama_server_moe_stream_io_threads",
            "llama_server_moe_cache_mib", "llama_server_moe_cache_cpu_share",
        )):
            raise ValueError("lazy tensor loading cannot be combined with MoE cache experiments")
    help_text = _read_help(binary, help_runner=help_runner)
    if not re.search(r"(?<![\w-])--lazy-mode(?![\w-])", help_text):
        raise RuntimeError("Selected llama-server does not advertise --lazy-mode")
    return ["--lazy-mode", mode]
