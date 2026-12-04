"""Launch a dedicated local LTX runtime with a validated adaptive startup plan."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import sys
from pathlib import Path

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


def launch_command(binary: Path, root: Path, port: int, plan: MemoryPlan) -> list[str]:
    if not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    args = [str(binary)]
    for flag, relative in ARTIFACTS.items():
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty LTX artifact: {path}")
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
        command = launch_command(binary, Path(args.model_dir).expanduser(), args.port, plan)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(plan.public(), indent=2), file=sys.stderr, flush=True)
    if args.print_command:
        print(shlex.join(command))
        return
    if plan.available_gib is not None and plan.budget_gib > int(plan.available_gib) - plan.headroom_gib:
        parser.error("Insufficient observed headroom. Stop other heavy runtimes or reduce --budget-gib.")
    os.execv(str(binary), command)


if __name__ == "__main__":
    main()
