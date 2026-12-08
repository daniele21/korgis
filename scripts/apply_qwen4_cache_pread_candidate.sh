#!/usr/bin/env bash
# Apply the isolated Qwen cache-fill candidate to a clean, exact upstream tree.
# Never install or publish a patched llama-server as an official release.
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: $0 PINNED_UPSTREAM_CHECKOUT" >&2
  exit 2
fi
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="$1"
PIN=1579b02545274244eb159d204218d8dfab37baf0
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$SOURCE" status --porcelain --untracked-files=all)" ]]
PATCH="$DIR/native/qwen4_cache_pread.patch"
git -C "$SOURCE" apply --check "$PATCH"
git -C "$SOURCE" apply "$PATCH"
BOUNDS="$DIR/native/qwen4_cache_bounds.patch"
git -C "$SOURCE" apply --check "$BOUNDS"
git -C "$SOURCE" apply "$BOUNDS"
FILE_ONLY="$DIR/native/qwen4_file_only.patch"
git -C "$SOURCE" apply --check "$FILE_ONLY"
git -C "$SOURCE" apply "$FILE_ONLY"
PIPELINE="$DIR/native/qwen4_cache_pipeline.patch"
git -C "$SOURCE" apply --check "$PIPELINE"
git -C "$SOURCE" apply "$PIPELINE"
PREFILL="$DIR/native/qwen4_cache_prefill.patch"
git -C "$SOURCE" apply --check "$PREFILL"
git -C "$SOURCE" apply "$PREFILL"
PLE="$DIR/native/qwen4_ple_pread.patch"
git -C "$SOURCE" apply --check "$PLE"
git -C "$SOURCE" apply "$PLE"
COMPACT="$DIR/native/qwen4_compact_scheduler.patch"
git -C "$SOURCE" apply --check "$COMPACT"
git -C "$SOURCE" apply "$COMPACT"
LOOKAHEAD="$DIR/native/qwen4_wave_lookahead.patch"
git -C "$SOURCE" apply --check "$LOOKAHEAD"
git -C "$SOURCE" apply "$LOOKAHEAD"
PLE_ONLY="$DIR/native/qwen4_ple_file_only.patch"
git -C "$SOURCE" apply --check "$PLE_ONLY"
git -C "$SOURCE" apply "$PLE_ONLY"
ZERO_OUTPUT="$DIR/native/qwen4_zero_output.patch"
git -C "$SOURCE" apply --check "$ZERO_OUTPUT"
git -C "$SOURCE" apply "$ZERO_OUTPUT"
cp "$DIR/native/expert_range_reader.h" "$SOURCE/src/korgis-expert-range-reader.h"
cp "$DIR/native/expert_read_pipeline.h" "$SOURCE/src/korgis-expert-read-pipeline.h"
cp "$DIR/native/expert_prefill_budget.h" "$SOURCE/src/korgis-expert-prefill-budget.h"
sed 's/"expert_range_reader.h"/"korgis-expert-range-reader.h"/' "$DIR/native/selected_row_reader.h" > "$SOURCE/src/korgis-selected-row-reader.h"
git -C "$SOURCE" diff --check
echo "Experimental Qwen cache-fill candidate applied; not an official release."
