"""Explicit, isolated provisioning for reviewed specialist llama-server recipes.

The registry selects an allowlisted recipe, never a command or download URL.
Serving only resolves a verified local receipt; it never provisions.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import urllib.request
from pathlib import Path

LOYAL_RECIPE = "loyal-metal-v1"
LOYAL_MODELS = frozenset({"loyal-6gb", "loyal-6gb-thinking"})
UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
METAL_COMMIT = "8f504eec6c21bf13002fb32ffde8996deb14744f"
PUBLISHER_BASE = "1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c"
PUBLISHER_REVISION = "5a1e0aadca6e25468146e0ef18e1f191102de693"
PATCH_SHA256 = "ca5c760cb0879a83279f9d0675892b1b8b9e0f7b62a736bb960a87f8784c39b6"
PATCH_URL = (
    "https://huggingface.co/LoyalAI/loyal-6gb/resolve/"
    + PUBLISHER_REVISION + "/runtime/llama-cpp-explicit-post.patch"
)
PATCH_EXCLUDES = ("ggml/src/ggml-cuda/*",)
CMAKE_FLAGS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DGGML_BACKEND_DL=OFF",
    "-DGGML_METAL=ON",
    "-DGGML_CUDA=OFF",
    "-DGGML_METAL_EMBED_LIBRARY=ON",
    "-DGGML_NATIVE=ON",
    "-DLLAMA_BUILD_SERVER=ON",
    "-DLLAMA_BUILD_TOOLS=ON",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_BUILD_UI=OFF",
)
MAX_PATCH_BYTES = 2_000_000


def validate_recipe(model: str, recipe: str) -> None:
    if recipe != LOYAL_RECIPE or model not in LOYAL_MODELS:
        raise ValueError(f"Unsupported managed runtime recipe for model '{model}'")


def _platform_check() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("The Loyal Metal runtime recipe requires Apple Silicon macOS")


def _spec() -> dict:
    return {
        "recipe": LOYAL_RECIPE,
        "upstream": UPSTREAM,
        "source_commit": METAL_COMMIT,
        "publisher_base": PUBLISHER_BASE,
        "publisher_revision": PUBLISHER_REVISION,
        "patch_sha256": PATCH_SHA256,
        "patch_excludes": list(PATCH_EXCLUDES),
        "cmake_flags": list(CMAKE_FLAGS),
        "platform": "darwin-arm64",
    }


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _runtime_dir(home: Path | None = None) -> Path:
    fingerprint = hashlib.sha256(json.dumps(_spec(), sort_keys=True).encode()).hexdigest()[:20]
    return (home if home is not None else Path.home()) / ".local-llm" / "runtimes" / (
        LOYAL_RECIPE + "-" + fingerprint
    )


def resolve_runtime_binary(model: str, recipe: str, *, home: Path | None = None) -> Path:
    """Verify cached runtime identity, without creating files or accessing the network."""
    validate_recipe(model, recipe)
    _platform_check()
    directory = _runtime_dir(home)
    binary = directory / "llama-server"
    receipt = directory / "receipt.json"
    try:
        if directory.is_symlink() or binary.is_symlink() or receipt.is_symlink():
            raise ValueError("unexpected symlink")
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if record.get("spec") != _spec() or not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError("invalid runtime receipt")
        if record.get("binary_sha256") != _digest(binary):
            raise ValueError("runtime binary checksum differs from receipt")
    except (OSError, ValueError, AttributeError) as exc:
        raise RuntimeError(
            f"Managed runtime '{recipe}' for '{model}' is missing or invalid. "
            f"Run 'local-llm runtime prepare {model}' explicitly. No stock runtime will be used."
        ) from exc
    return binary


def _patch_bytes(home: Path | None = None) -> bytes:
    root = home if home is not None else Path.home()
    local = root / ".lmstudio" / "models" / "LoyalAI" / "loyal-6gb" / "runtime" / "llama-cpp-explicit-post.patch"
    if local.is_file():
        with local.open("rb") as stream:
            payload = stream.read(MAX_PATCH_BYTES + 1)
    else:
        with urllib.request.urlopen(PATCH_URL, timeout=60) as stream:
            payload = stream.read(MAX_PATCH_BYTES + 1)
    if len(payload) > MAX_PATCH_BYTES or hashlib.sha256(payload).hexdigest() != PATCH_SHA256:
        raise RuntimeError("Loyal publisher patch checksum mismatch; refusing to build")
    return payload


def _run(args: list[str], *, cwd: Path, timeout: int) -> None:
    # Separate process group so a timed out/cancelled build cannot leave compiler children.
    process = subprocess.Popen(args, cwd=cwd, start_new_session=True)
    try:
        status = process.wait(timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    if status:
        raise subprocess.CalledProcessError(status, args)


def _build(stage: Path, payload: bytes) -> None:
    for tool in ("git", "cmake", "clang"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Loyal runtime preparation requires '{tool}' on PATH")
    source = stage / "source"
    patch = stage / "publisher.patch"
    patch.write_bytes(payload)
    _run(["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM, str(source)],
         cwd=stage, timeout=480)
    _run(["git", "checkout", "--detach", METAL_COMMIT], cwd=source, timeout=240)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, timeout=30, text=True).strip()
    if actual != METAL_COMMIT:
        raise RuntimeError("Loyal source checkout does not match pinned commit")
    # This recipe is Metal-only: the publisher CUDA hunks are intentionally excluded.
    # All core and conversion hunks must still apply exactly; no fuzzy/three-way fallback.
    exclusions = [f"--exclude={pattern}" for pattern in PATCH_EXCLUDES]
    _run(["git", "apply", "--check", *exclusions, str(patch)], cwd=source, timeout=60)
    _run(["git", "apply", *exclusions, str(patch)], cwd=source, timeout=60)
    _run(["cmake", "-S", ".", "-B", "build", *CMAKE_FLAGS], cwd=source, timeout=240)
    _run(["cmake", "--build", "build", "--config", "Release", "--target", "llama-server", "--parallel", "4"],
         cwd=source, timeout=1800)
    shutil.copy2(source / "build" / "bin" / "llama-server", stage / "llama-server")
    shutil.rmtree(source)
    patch.unlink()
    # Smoke the standalone output after deleting the build tree: no build-path dylibs can mask missing dependencies.
    from .llama_server_compat import validate_llama_server_binary
    compatibility = validate_llama_server_binary(stage / "llama-server")
    if compatibility.identity is None or not METAL_COMMIT.startswith(compatibility.identity.commit):
        raise RuntimeError("Built Loyal runtime does not identify the pinned Metal commit")


def prepare_runtime(model: str, recipe: str, *, home: Path | None = None) -> Path:
    """Explicit network/build operation. Publish only a complete verified runtime."""
    validate_recipe(model, recipe)
    _platform_check()
    import fcntl

    destination = _runtime_dir(home)
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    # Serialize preparation for this recipe, including both thinking modes.
    lock_path = parent / (destination.name + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is preparing the Loyal runtime; retry after it finishes") from exc
        if destination.exists() or destination.is_symlink():
            # No overwrite: corrupt runtime must be explicitly investigated/removed.
            return resolve_runtime_binary(model, recipe, home=home)
        with tempfile.TemporaryDirectory(prefix=destination.name + "-stage-", dir=parent) as temporary:
            stage = Path(temporary)
            payload = _patch_bytes(home)
            _build(stage, payload)
            (stage / "receipt.json").write_text(json.dumps({
                "spec": _spec(),
                "binary_sha256": _digest(stage / "llama-server"),
            }, indent=2) + "\n", encoding="utf-8")
            # Move only the verified executable + receipt, atomically, on the same volume.
            stage.rename(destination)
        return resolve_runtime_binary(model, recipe, home=home)
