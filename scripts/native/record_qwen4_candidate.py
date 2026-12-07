"""Record only the isolated candidate's attributable build/CLI evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def executable_digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("candidate executable missing")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record(root: Path, backend: str, upstream: str, patched: str,
           patched_tree: str, korgis: str, korgis_tree: str) -> dict:
    revisions = (upstream, patched, patched_tree, korgis, korgis_tree)
    if any(re.fullmatch(r"[a-f0-9]{40}", value) is None for value in revisions):
        raise ValueError("invalid candidate source identity")
    if upstream != "1579b02545274244eb159d204218d8dfab37baf0" or patched == upstream:
        raise ValueError("candidate must have a distinct patched source identity")
    if backend not in ("cpu", "metal"):
        raise ValueError("unsupported candidate build backend")
    binary = root / "bin" / "llama-server-qwen4-experimental"
    if not binary.is_file() or binary.is_symlink():
        raise ValueError("candidate executable missing")
    version = subprocess.run(
        [str(binary), "--version"], capture_output=True, text=True, timeout=30, check=True,
    )
    version_text = version.stdout + version.stderr
    if patched not in version_text or upstream[:7] in version_text:
        raise ValueError("candidate CLI identity does not match patched source")
    help_result = subprocess.run(
        [str(binary), "--help"], capture_output=True, text=True, timeout=30, check=True,
    )
    help_text = help_result.stdout + help_result.stderr
    flags = ["--load-mode", "--lazy-mode", "--cpu-moe", "--no-repack",
             "--moe-cache-mib", "--moe-cache-cpu-share", "--parallel"]
    for flag in flags:
        if not re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text):
            raise ValueError(f"candidate CLI lacks {flag}")
    smoke_digest = executable_digest(root / "bin" / "korgis-qwen4-device-smoke")
    return {
        "schema": "korgis-qwen4-experimental-build-v1",
        "backend": backend,
        "upstream_commit": upstream,
        "patched_source_commit": patched,
        "patched_source_tree": patched_tree,
        "korgis_checkout_commit": korgis,
        "korgis_checkout_tree": korgis_tree,
        "binary_sha256": executable_digest(binary),
        "device_smoke_sha256": smoke_digest,
        "candidate_fit_sha256": executable_digest(root / "bin" / "korgis-qwen4-candidate-fit"),
        "verified_cli_flags": flags,
        "guarded_http": True,
        "official_release": False,
        "model_inference_exercised": False,
        "device_memory_safety_claim": False,
    }


if __name__ == "__main__":
    if len(sys.argv) != 8:
        raise SystemExit("candidate root, backend and five revisions required")
    root = Path(sys.argv[1])
    receipt = record(root, *sys.argv[2:])
    with (root / "candidate-identity.json").open("x", encoding="utf-8") as out:
        json.dump(receipt, out, sort_keys=True, indent=2)
        out.write("\n")
    print("Candidate source/binary identity and CLI verified.")
