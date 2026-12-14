#!/usr/bin/env bash
# Explicit operator-owned checkout; no driver, system package or model changes.
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: bash scripts/setup_dgx_spark.sh LLAMA_SOURCE EXACT_COMMIT NEW_BUILD_DIR" >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="$(cd "$1" && pwd)"
revision="$2"
build="$3"
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || { echo "Linux ARM64 required" >&2; exit 2; }
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo "Exact source commit required" >&2; exit 2; }
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$revision" ]] || { echo "Source revision mismatch" >&2; exit 2; }
[[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=all)" ]] || { echo "Source checkout is dirty" >&2; exit 2; }
[[ "$build" == /* && ! -e "$build" && ! -L "$build" ]] || { echo "New absolute build path required" >&2; exit 2; }
for tool in cmake nvcc nvidia-smi uv git sha256sum; do
  command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool" >&2; exit 2; }
done
nvidia-smi --query-gpu=name --format=csv,noheader | grep -Ex 'NVIDIA GB10( Grace Blackwell Superchip)?' >/dev/null
# Keep the locked Korgis environment; fail on unsupported ARM64 dependency.
cd "$root"
uv sync --frozen --extra dev
# NVIDIA Spark playbook: architecture-specific CUDA target.
mkdir "$build"
cmake -S "$source_dir" -B "$build" -DGGML_CUDA=ON \
  -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --config Release --target llama-server llama-bench -j 4
binary="$build/bin/llama-server"
test -x "$binary"
test -x "$build/bin/llama-bench"
"$binary" --version
sha256sum "$binary" "$build/bin/llama-bench" > "$build/binary-sha256.txt"
printf '%s\n' "$revision" > "$build/source-revision.txt"
uv run --frozen python -m local_llm_server.dgx_spark --llama-server "$binary" | tee "$build/gb10-preflight.json"
echo "Build and read-only preflight complete; no model loaded."
