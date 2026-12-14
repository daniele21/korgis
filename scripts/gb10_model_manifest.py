"""Plan pinned GB10 model weight artifacts. Metadata only; never downloads weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

# Research candidates, NOT runnable registry entries or memory-fit claims.
PROFILES = {
    "qwen4-q4": ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M", "llama_server",
                 "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M", "gguf"),
    "qwen38-nvfp4": ("nvidia/Qwen3.8-27B-NVFP4", "NVFP4", "vllm_external", None, "safetensors"),
    "gpt-oss-120b-mxfp4": ("openai/gpt-oss-120b", "MXFP4", "vllm_external", None, "safetensors"),
    "gpt-oss-120b-gguf": ("ggml-org/gpt-oss-120b-GGUF", "MXFP4", "llama_server",
                          "gpt-oss-120b-MXFP4", "gguf"),
    "nemotron-super-nvfp4": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4", "NVFP4",
                             "vllm_external", None, "safetensors"),
    "deepseek-v4-flash-iq3": ("unsloth/DeepSeek-V4-Flash-0731-GGUF", "UD-IQ3_XXS",
                              "llama_server", "UD-IQ3_XXS/DeepSeek-V4-Flash-0731-UD-IQ3_XXS", "gguf"),
    "glm-flash-iq2": ("unsloth/GLM-5.3-Flash-GGUF", "UD-IQ2_XXS",
                      "llama_server", "UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS", "gguf"),
}
_SHA = re.compile(r"[0-9a-f]{64}")
_REV = re.compile(r"[0-9a-f]{40}")


def _gguf_files(names: list[str], prefix: str) -> list[str]:
    single = prefix + ".gguf"
    pattern = re.compile(re.escape(prefix) + r"-(\d{5})-of-(\d{5})\.gguf")
    numbered = [(n, pattern.fullmatch(n)) for n in names if pattern.fullmatch(n)]
    if single in names and not numbered:
        return [single]
    if single in names or not numbered:
        raise ValueError("Missing or ambiguous GGUF weight bundle")
    totals = {int(m.group(2)) for _, m in numbered}
    if len(totals) != 1:
        raise ValueError("Inconsistent GGUF shard totals")
    total = totals.pop()
    if sorted(int(m.group(1)) for _, m in numbered) != list(range(1, total + 1)):
        raise ValueError("Incomplete GGUF shard sequence")
    return sorted(n for n, _ in numbered)


def make_manifest(key: str, info: Any) -> dict[str, Any]:
    repo, quant, backend, prefix, fmt = PROFILES[key]
    revision = info.sha
    if not isinstance(revision, str) or not _REV.fullmatch(revision):
        raise ValueError("Missing immutable Hub revision")
    siblings = {s.rfilename: s for s in info.siblings or []}
    names = list(siblings)
    selected = (_gguf_files(names, prefix) if fmt == "gguf" else
                sorted(n for n in names if n.endswith(".safetensors") and "/" not in n))
    if not selected:
        raise ValueError("No matching weights")
    files = []
    for name in selected:
        item = siblings[name]
        lfs = getattr(item, "lfs", None)
        digest = getattr(lfs, "sha256", None)
        size = getattr(item, "size", None)
        if (not isinstance(digest, str) or not _SHA.fullmatch(digest)
                or not isinstance(size, int) or isinstance(size, bool) or size <= 0):
            raise ValueError("Missing LFS SHA-256 or byte size for selected weight: " + name)
        files.append({"path": name, "bytes": size, "sha256": digest})
    return {
        "schema_version": 1, "profile": key, "repo_id": repo, "revision": revision,
        "quantization": quant, "backend_candidate": backend, "format": fmt,
        "weight_files": files, "weight_bytes": sum(f["bytes"] for f in files),
        "scope": "weight_files_only_not_full_snapshot",
        "status": "remote_metadata_only",
        "local_bytes_verified": False, "runtime_qualified": False, "load_authorized": False,
    }


def verify_local(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    """Hash only the pinned selected weights; does not qualify tokenizer/config."""
    if manifest.get("schema_version") != 1 or not _REV.fullmatch(str(manifest.get("revision"))):
        raise ValueError("Invalid manifest")
    key = manifest.get("profile")
    if key not in PROFILES or manifest.get("repo_id") != PROFILES[key][0]:
        raise ValueError("Unknown or mismatched profile")
    files = manifest.get("weight_files")
    if not isinstance(files, list) or not files:
        raise ValueError("Empty manifest")
    names = [f["path"] for f in files]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate weight paths")
    _, _, _, prefix, fmt = PROFILES[key]
    if fmt == "gguf" and set(_gguf_files(names, prefix)) != set(names):
        raise ValueError("Unexpected GGUF weights")
    if fmt == "safetensors" and any("/" in n or not n.endswith(".safetensors") for n in names):
        raise ValueError("Unexpected Safetensors path")
    total = 0
    for item in files:
        relative = PurePosixPath(item["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
            raise ValueError("Unsafe weight path")
        path = root.joinpath(*relative.parts)
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError("Missing or mismatched local weight: " + str(relative))
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError("SHA-256 mismatch: " + str(relative))
        total += item["bytes"]
    if total != manifest["weight_bytes"]:
        raise ValueError("Manifest byte total mismatch")
    return {**manifest, "status": "local_weight_bytes_verified", "local_bytes_verified": True,
            "runtime_qualified": False, "load_authorized": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    lock = sub.add_parser("lock")
    lock.add_argument("profile", choices=PROFILES)
    lock.add_argument("--revision", required=True, help="Reviewed immutable 40-character Hub commit")
    verify = sub.add_parser("verify")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "list":
        output = {key: {"repo_id": p[0], "quantization": p[1], "backend": p[2],
                        "status": "candidate"} for key, p in PROFILES.items()}
    elif args.command == "lock":
        if not _REV.fullmatch(args.revision):
            parser.error("--revision must be an immutable 40-character commit")
        from huggingface_hub import HfApi

        info = HfApi(endpoint="https://huggingface.co").model_info(
            PROFILES[args.profile][0], revision=args.revision, files_metadata=True, timeout=30
        )
        if info.sha != args.revision:
            raise ValueError("Hub returned a different revision")
        output = make_manifest(args.profile, info)
    else:
        output = verify_local(json.loads(args.manifest.read_text()), args.root)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
