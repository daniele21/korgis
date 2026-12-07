#!/usr/bin/env bash
# Build the isolated patched Qwen candidate, never install or activate it.
# Source checkout must be disposable, clean and at the exact pinned upstream.
set -euo pipefail

if [[ $# != 2 || "$2" != /* ]]; then
  echo "Usage: bash scripts/build_qwen4_candidate.sh PINNED_UPSTREAM_CHECKOUT NEW_ABSOLUTE_OUTPUT_DIRECTORY" >&2
  exit 2
fi
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
SOURCE="$(cd "$1" && pwd)"
DEST="$2"
PIN=1579b02545274244eb159d204218d8dfab37baf0
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SOURCE" status --porcelain --untracked-files=all)" ]]
[[ ! -e "$DEST" && ! -L "$DEST" ]] || {
  echo "Candidate destination already exists; refusing overwrite" >&2
  exit 1
}
git -C "$ROOT" diff --quiet HEAD -- scripts/native scripts/apply_qwen4_cache_pread_candidate.sh scripts/build_qwen4_candidate.sh tests/native/qwen4_file_only_smoke.cpp tests/native/expert_range_reader_test.cpp
KORGIS_SHA="$(git -C "$ROOT" rev-parse HEAD)"
KORGIS_TREE="$(git -C "$ROOT" rev-parse 'HEAD^{tree}')"
BACKEND_FLAGS=(-DGGML_NATIVE=OFF)
case "$(uname -s):$(uname -m)" in
  Darwin:arm64) BACKEND=metal; BACKEND_FLAGS+=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON) ;;
  Linux:*) BACKEND=cpu; BACKEND_FLAGS+=(-DGGML_METAL=OFF) ;;
  *) echo "Unsupported candidate build host" >&2; exit 1 ;;
esac
for tool in git cmake python3 c++; do command -v "$tool" >/dev/null; done
mkdir -p "$(dirname "$DEST")"
LOCK="$DEST.lock"
mkdir "$LOCK" || { echo "Candidate build destination is locked" >&2; exit 1; }
SCRATCH=""
STAGE=""
cleanup() {
  [[ -z "$SCRATCH" ]] || rm -rf "$SCRATCH"
  [[ -z "$STAGE" ]] || rm -rf "$STAGE"
  rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
SCRATCH="$(mktemp -d)"
STAGE="$(mktemp -d "$(dirname "$DEST")/.qwen-candidate.XXXXXXXX")"

python3 "$DIR/native/run_expert_reader_smoke.py"
bash "$DIR/apply_qwen4_cache_pread_candidate.sh" "$SOURCE"
python3 "$DIR/prepare_qwen4_guarded_loader.py" "$SOURCE" --http
cp "$ROOT/tests/native/qwen4_file_only_smoke.cpp" "$SOURCE/src/korgis-file-only-smoke.cpp"
cp "$DIR/native/qwen4_candidate_fit.cpp" "$SOURCE/src/korgis-qwen4-candidate-fit.cpp"
cat >> "$SOURCE/src/CMakeLists.txt" <<'CMAKE'

add_executable(korgis-file-only-smoke korgis-file-only-smoke.cpp)
target_link_libraries(korgis-file-only-smoke PRIVATE llama)
target_compile_features(korgis-file-only-smoke PRIVATE cxx_std_17)
add_executable(korgis-qwen4-candidate-fit korgis-qwen4-candidate-fit.cpp)
target_link_libraries(korgis-qwen4-candidate-fit PRIVATE llama-common llama)
target_include_directories(korgis-qwen4-candidate-fit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(korgis-qwen4-candidate-fit PRIVATE cxx_std_17)
CMAKE
# Commit the exact patched tree in this disposable upstream checkout.
# Never identify modified source with the official v1.1.1 source commit.
git -C "$SOURCE" add src ggml/src tools/server/server.cpp
git -C "$SOURCE" diff --cached --check
STAMP="$(git -C "$SOURCE" show -s --format=%cI "$PIN")"
GIT_AUTHOR_DATE="$STAMP" GIT_COMMITTER_DATE="$STAMP" \
  git -C "$SOURCE" -c user.name='Korgis experimental builder' \
  -c user.email='candidate@korgis.invalid' -c commit.gpgsign=false \
  -c core.hooksPath=/dev/null commit --quiet -m "Korgis Qwen4 experimental candidate"
PATCHED="$(git -C "$SOURCE" rev-parse HEAD)"
PATCHED_TREE="$(git -C "$SOURCE" rev-parse 'HEAD^{tree}')"
[[ "$PATCHED" != "$PIN" ]]
[[ "$(git -C "$SOURCE" rev-parse HEAD^)" == "$PIN" ]]
[[ -z "$(git -C "$SOURCE" status --porcelain --untracked-files=all)" ]]
cmake -S "$SOURCE" -B "$SCRATCH/build" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_IS_DEV=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_COMMIT="$PATCHED" -DLLAMA_BUILD_NUMBER=2 \
  -DBUILD_SHARED_LIBS=OFF "${BACKEND_FLAGS[@]}"
cmake --build "$SCRATCH/build" --config Release --target korgis-file-only-smoke llama-server korgis-qwen4-candidate-fit --parallel 3
"$SCRATCH/build/bin/korgis-file-only-smoke" "$SCRATCH"
"$SCRATCH/build/bin/korgis-qwen4-candidate-fit" --diagnostic-contract
mkdir "$STAGE/bin"
# The experimental executable has a distinct name outside official discovery.
mv "$SCRATCH/build/bin/llama-server" "$STAGE/bin/llama-server-qwen4-experimental"
mv "$SCRATCH/build/bin/korgis-file-only-smoke" "$STAGE/bin/korgis-qwen4-device-smoke"
mv "$SCRATCH/build/bin/korgis-qwen4-candidate-fit" "$STAGE/bin/korgis-qwen4-candidate-fit"
rm -rf "$SCRATCH/build/bin"
python3 "$DIR/native/record_qwen4_candidate.py" "$STAGE" "$BACKEND" "$PIN" "$PATCHED" "$PATCHED_TREE" "$KORGIS_SHA" "$KORGIS_TREE"
[[ ! -e "$DEST" && ! -L "$DEST" ]]
mv "$STAGE" "$DEST"
STAGE=""
echo "Experimental build + synthetic mmap/CLI proof only. No GGUF inference, activation or memory admission discount."
