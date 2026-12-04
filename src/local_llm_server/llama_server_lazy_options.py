"""Explicit v1.1.1 lazy tensor CLI policy; no resident-memory discount."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping

from .llama_server_v1_options import _read_help, validate_v111_cache_config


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
        )):
            raise ValueError("lazy tensor loading cannot be combined with explicit SSD expert streaming")
    placement = cfg.get("llama_server_expert_placement")
    if placement is None:
        placement = "auto"
    if placement not in ("auto", "cpu"):
        raise ValueError("llama_server_expert_placement must be auto or cpu")
    for key in ("LLAMA_ARG_CPU_MOE", "LLAMA_ARG_N_CPU_MOE", "LLAMA_ARG_OVERRIDE_TENSOR",
                "LLAMA_ARG_REPACK", "LLAMA_ARG_MOE_CACHE_MIB", "LLAMA_ARG_MOE_CACHE_CPU_SHARE",
                "LLAMA_ARG_NO_HOST", "LLAMA_MOE_CACHE_TRACE"):
        if os.getenv(key) is not None:
            raise ValueError(f"Use Korgis expert placement configuration, not {key}")
    if placement == "cpu" and (mode == "off" or load_mode != "mmap"):
        raise ValueError("experimental CPU expert placement requires lazy on/auto and mmap")
    validate_v111_cache_config(cfg)
    help_text = _read_help(binary, help_runner=help_runner)
    if not re.search(r"(?<![\w-])--lazy-mode(?![\w-])", help_text):
        raise RuntimeError("Selected llama-server does not advertise --lazy-mode")
    args = ["--lazy-mode", mode]
    if placement == "cpu":
        if not re.search(r"(?<![\w-])--cpu-moe(?![\w-])", help_text):
            raise RuntimeError("Selected llama-server does not advertise --cpu-moe")
        args.append("--cpu-moe")
    repack = cfg.get("llama_server_repack_mode")
    if repack is not None:
        if repack not in ("on", "off"):
            raise ValueError("llama_server_repack_mode must be on or off")
        flag = "--no-repack" if repack == "off" else "--repack"
        if not re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text):
            raise RuntimeError(f"Selected llama-server does not advertise {flag}")
        args.append(flag)
    return args
