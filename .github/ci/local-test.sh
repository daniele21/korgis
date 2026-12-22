#!/usr/bin/env bash
# Bounded deterministic validation for central Mac CI.
# This is NOT the complete risk-based Korgis CI (matrix, UI, security, release).
set -euo pipefail

python3 scripts/verify_repository.py --skip-specialists
python3 scripts/verify_operations.py
python3 scripts/verify_e2e.py
PYTHONPATH=src python3 -m unittest discover -s tests -p test_runtime_provisioning.py -v

# Explicit one-shot native preparation: diagnostic branch only, never normal CI.
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "Expected Apple Silicon macOS"; exit 2
fi
if [[ ! -f "$HOME/.lmstudio/models/LoyalAI/loyal-6gb/loyal-6gb.gguf" ]]; then
  echo "Loyal artifact absent on selected runner; do not download 6 GB automatically"; exit 2
fi
if pgrep -x llama-server >/dev/null 2>&1; then
  echo "Another llama-server is active; refusing native build contention"; exit 2
fi
PYTHONPATH=src python3 - <<'PY'
from local_llm_server.runtime_provisioning import prepare_runtime, resolve_runtime_binary, LOYAL_RECIPE, _digest
binary = prepare_runtime("loyal-6gb", LOYAL_RECIPE)
assert binary == resolve_runtime_binary("loyal-6gb-thinking", LOYAL_RECIPE)
print("LOYAL_RUNTIME_PREPARED", "sha256="+_digest(binary))
PY
