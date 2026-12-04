"""Launch a dedicated local LTX runtime with a validated adaptive startup plan."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import sys
from pathlib import Path
from typing import Literal

from .adaptive_memory import PROFILES, MemoryPlan, plan_memory
from .resource_observation import _observer_for_platform
from .stable_diffusion_cpp_compat import resolve_sd_server_binary

DEFAULT_ROOT = "~/.local-llm/models/ltx-2.5-distilled-gguf-q4"
ARTIFACTS = {
    "--diffusion-model": "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf",
    "--llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "--vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "--audio-vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
}

TextEncoder = Literal["bf16", "q8_0"]
TEXT_ENCODERS = {
    "bf16": ARTIFACTS["--llm"],
    "q8_0": "text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf",
}


def artifact_paths(text_encoder: TextEncoder = "bf16") -> dict[str, str]:
    if text_encoder not in TEXT_ENCODERS:
        raise ValueError("Unsupported LTX text encoder.")
    return {**ARTIFACTS, "--llm": TEXT_ENCODERS[text_encoder]}


def launch_command(binary: Path, root: Path, port: int, plan: MemoryPlan,
                   *, text_encoder: TextEncoder = "bf16") -> list[str]:
    if not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    args = [str(binary)]
    for flag, relative in artifact_paths(text_encoder).items():
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            if flag == "--llm" and text_encoder == "q8_0":
                raise ValueError(f"Q8_0 encoder not installed: {path}. Convert the original LTX encoder with sd-cli first (see Video Studio docs).")
            raise ValueError(f"Missing or empty LTX artifact: {path}")
        if flag == "--llm" and text_encoder == "q8_0":
            with path.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError("Q8_0 text encoder is not a GGUF file.")
        args += [flag, str(path)]
    return args + plan.arguments() + [
        "--listen-ip", "127.0.0.1", "--listen-port", str(port),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="automatic")
    parser.add_argument("--budget-gib", type=int)
    parser.add_argument("--headroom-gib", type=int, default=4)
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--extended-flash-attention", action="store_true")
    parser.add_argument("--vae-direct-convolution", action="store_true")
    parser.add_argument("--residency-trace", action="store_true")
    parser.add_argument("--text-encoder", choices=TEXT_ENCODERS, default="bf16")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--model-dir", default=DEFAULT_ROOT)
    parser.add_argument("--sd-server-bin")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() not in ("arm64", "aarch64"):
        parser.error("This initial launcher targets Apple Silicon Metal.")
    try:
        snapshot = _observer_for_platform().snapshot()
        plan = plan_memory(snapshot, args.profile, args.budget_gib, args.prefetch, args.headroom_gib,
                           extended_flash_attention=args.extended_flash_attention,
                           vae_direct_convolution=args.vae_direct_convolution, residency_trace=args.residency_trace)
        binary = resolve_sd_server_binary({"sd_server_bin": args.sd_server_bin})
        command = launch_command(binary, Path(args.model_dir).expanduser(), args.port, plan,
                                 text_encoder=args.text_encoder)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({**plan.public(), "text_encoder": args.text_encoder}, indent=2), file=sys.stderr, flush=True)
    if args.print_command:
        print(shlex.join(command))
        return
    if plan.available_gib is not None and plan.budget_gib > int(plan.available_gib) - plan.headroom_gib:
        parser.error("Insufficient observed headroom. Stop other heavy runtimes or reduce --budget-gib.")
    os.execv(str(binary), command)


if __name__ == "__main__":
    main()
