#!/usr/bin/env bash
# Build a pinned llama.cpp v1 Metal backend; never switch an active runtime.
set -euo pipefail

UPSTREAM="https://github.com/ggml-org/llama.cpp.git"
SOURCE_COMMIT="2d8a32502909ca065c41c4cf5f2fb1c427c047fc"
RELEASE="v1.0.0"
SHORT_COMMIT="2d8a325"
ROOT="$HOME/.local-llm/engines/llama-cpp"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage: bash scripts/install_llama_cpp_v1_macos.sh [--root ABSOLUTE_DIRECTORY] [--release v1.0.0|v1.1.1]
Build pinned llama.cpp v1.0.0 (default) or v1.1.1 with Metal on Apple Silicon into a versioned directory.
Requires Xcode Command Line Tools, git, and CMake.
Never overwrite an existing binary, activate it, change PATH or restart Korgis.
Select LOCAL_LLM_SERVER_BIN explicitly; rollback to the previous verified binary.
EOF
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --release)
      case "${2:-}" in
        v1.0.0) RELEASE=v1.0.0; SOURCE_COMMIT=2d8a32502909ca065c41c4cf5f2fb1c427c047fc; SHORT_COMMIT=2d8a325 ;;
        v1.1.1) RELEASE=v1.1.1; SOURCE_COMMIT=1579b02545274244eb159d204218d8dfab37baf0; SHORT_COMMIT=1579b02 ;;
        *) echo "Error: unsupported release" >&2; exit 2 ;;
      esac
      shift 2 ;;
    --root)
      if [[ $# -lt 2 || "$2" != /* ]]; then
        echo "Error: --root requires an absolute directory." >&2
        exit 2
      fi
      ROOT="$2"
      shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Error: unexpected argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Error: the Metal build requires Apple Silicon macOS." >&2
  exit 1
fi
for tool in git cmake shasum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Error: missing required tool: $tool" >&2
    exit 1
  fi
done

DESTINATION="$ROOT/$RELEASE-$SHORT_COMMIT"
mkdir -p "$ROOT"
LOCK="$ROOT/.llama-v1-install.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "Error: another installation owns this destination root; refusing to proceed." >&2
  exit 1
fi
SCRATCH=""
STAGE=""
cleanup() {
  if [[ -n "$SCRATCH" ]]; then rm -rf "$SCRATCH"; fi
  if [[ -n "$STAGE" ]]; then rm -rf "$STAGE"; fi
  rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ -e "$DESTINATION" || -L "$DESTINATION" ]]; then
  echo "Error: destination already exists; refusing to overwrite: $DESTINATION" >&2
  exit 1
fi
SCRATCH="$(mktemp -d)"
STAGE="$(mktemp -d "$ROOT/.llama-v1-staging.XXXXXXXX")"

SOURCE="$SCRATCH/upstream"
BUILD="$SCRATCH/build"
git init --quiet "$SOURCE"
git -C "$SOURCE" remote add origin "$UPSTREAM"
git -C "$SOURCE" fetch --quiet --depth 1 origin "$SOURCE_COMMIT"
git -C "$SOURCE" checkout --quiet --detach FETCH_HEAD
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$SOURCE_COMMIT"
git -C "$SOURCE" submodule update --init --recursive --depth 1

# A separate diagnostic target, not a patch to llama-server or core inference.
if [[ "$RELEASE" == v1.1.1 ]]; then
  cp "$SCRIPT_DIR/native/qwen4_fit_buffers.cpp" "$SOURCE/tools/fit-params/korgis-fit-buffers.cpp"
  cat >> "$SOURCE/tools/fit-params/CMakeLists.txt" <<'EOF'

add_executable(korgis-fit-buffers korgis-fit-buffers.cpp)
target_link_libraries(korgis-fit-buffers PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(korgis-fit-buffers PRIVATE cxx_std_17)
EOF
fi

cmake -S "$SOURCE" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_IS_DEV=OFF \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON
TARGETS=(llama-server)
if [[ "$RELEASE" == v1.1.1 ]]; then TARGETS+=(llama-fit-params korgis-fit-buffers); fi
cmake --build "$BUILD" --config Release --target "${TARGETS[@]}" --parallel 3

# Move, do not merely copy: the original build-directory dylibs must be
# absent when we probe this relocated artifact. Link own libraries statically
# so the final executable cannot retain an absolute @rpath into $SCRATCH.
mv "$BUILD/bin" "$STAGE/bin"
BINARY="$STAGE/bin/llama-server"
test -x "$BINARY"
VERSION="$("$BINARY" --version 2>&1)"
HELP="$("$BINARY" --help 2>&1)"
if [[ "$VERSION" != *"${RELEASE#v}"* || "$VERSION" != *"$SHORT_COMMIT"* ]]; then
  echo "Error: built binary lacks exact release source attribution." >&2
  exit 1
fi
FLAGS=(--parallel --gpu-layers --cache-type-k --cache-type-v --load-mode)
if [[ "$RELEASE" == v1.0.0 ]]; then
  FLAGS+=(--moe-cache-mib --moe-cache-cpu-share)
  if [[ "$HELP" != *f8_e4m3* ]]; then
    echo "Error: built binary does not advertise FP8 KV." >&2
    exit 1
  fi
else
  FLAGS+=(--lazy-mode)
fi
for flag in "${FLAGS[@]}"; do
  if [[ "$HELP" != *"$flag"* ]]; then
    echo "Error: built binary is missing expected CLI flag $flag." >&2
    exit 1
  fi
done

HASH="$(shasum -a 256 "$BINARY" | awk '{print $1}')"
if [[ "$RELEASE" == v1.1.1 ]]; then
  FIT="$STAGE/bin/llama-fit-params"
  test -x "$FIT"
  FIT_VERSION="$("$FIT" --version 2>&1)"
  FIT_HELP="$("$FIT" --help 2>&1)"
  if [[ "$FIT_VERSION" != *"$SHORT_COMMIT"* || "$FIT_HELP" != *--fit-print* || "$FIT_HELP" != *--lazy-mode* ]]; then
    echo "Error: fit diagnostic lacks expected release/options." >&2
    exit 1
  fi
  FIT_HASH="$(shasum -a 256 "$FIT" | awk '{print $1}')"
  FULL="$STAGE/bin/korgis-fit-buffers"
  test -x "$FULL"
  FULL_VERSION="$("$FULL" --version 2>&1)"
  FULL_HELP="$("$FULL" --help 2>&1)"
  if [[ "$FULL_VERSION" != *"$SHORT_COMMIT"* || "$FULL_HELP" != *--fit-print* ]]; then
    echo "Error: full-buffer diagnostic lacks expected release/options." >&2
    exit 1
  fi
  FULL_HASH="$(shasum -a 256 "$FULL" | awk '{print $1}')"
  FULL_SOURCE_HASH="$(shasum -a 256 "$SCRIPT_DIR/native/qwen4_fit_buffers.cpp" | awk '{print $1}')"
  printf '{"upstream":"ggml-org/llama.cpp","tag":"%s","source_commit":"%s","binary_sha256":"%s","fit_binary_sha256":"%s","full_fit_binary_sha256":"%s","full_fit_source_sha256":"%s","backend":"metal"}\n' \
    "$RELEASE" "$SOURCE_COMMIT" "$HASH" "$FIT_HASH" "$FULL_HASH" "$FULL_SOURCE_HASH" > "$STAGE/build-identity.json"
else
  printf '{"upstream":"ggml-org/llama.cpp","tag":"%s","source_commit":"%s","binary_sha256":"%s","backend":"metal"}\n' \
    "$RELEASE" "$SOURCE_COMMIT" "$HASH" > "$STAGE/build-identity.json"
fi

# Same-filesystem rename: atomic promotion, no PATH/config/runtime changes.
mv "$STAGE" "$DESTINATION"
echo "Installed attributable llama.cpp $RELEASE ($SHORT_COMMIT)."
echo "Binary SHA-256: $HASH"
printf 'Select explicitly: export LOCAL_LLM_SERVER_BIN="%s/bin/llama-server"\n' "$DESTINATION"
echo "Native build/CLI proof is not real GGUF inference or memory evidence."
