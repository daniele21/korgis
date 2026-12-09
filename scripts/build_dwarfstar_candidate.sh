#!/usr/bin/env bash
# Build the original upstream, not a fork. Never install or activate it.
set -euo pipefail
PIN=807d81acad0eef16bf07fd2b15bc2c502b68e5e3
[[ $# == 1 && "$(uname -s):$(uname -m)" == "Darwin:arm64" ]] || { echo "Usage: $0 PINNED_DS4_CHECKOUT"; exit 2; }
ROOT="$(cd "$1" && pwd)"
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$PIN" ]]
[[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=all)" ]]
[[ ! -e "$ROOT/ds4-server" && ! -e "$ROOT/ds4-bench" ]]
make -C "$ROOT" -j3 ds4-server ds4-bench
"$ROOT/ds4-server" --help >/dev/null
printf 'DWARFSTAR_REVISION=%s\n' "$PIN"
printf 'DWARFSTAR_BINARY_SHA256=%s\n' "$(shasum -a 256 "$ROOT/ds4-server" | awk '{print $1}')"
echo "Build only. No model download, model load or serving qualification."
