#!/usr/bin/env bash
# Bounded deterministic validation for central Mac CI.
# This is NOT the complete risk-based Korgis CI (matrix, UI, security, release).
set -euo pipefail

python3 scripts/verify_repository.py --skip-specialists
python3 scripts/verify_operations.py
python3 scripts/verify_e2e.py
PYTHONPATH=src python3 -m unittest discover -s tests -p test_runtime_provisioning.py -v

# One-shot HTTP/model smoke: only on an idle Apple Silicon Mac with the pinned artifact.
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || exit 2
if pgrep -x llama-server >/dev/null 2>&1; then
  echo "An inference server is already active; refusing contention"; exit 2
fi
python=""
for candidate in "$HOME/Personal/experiments/korgis/.venv/bin/python" "$HOME/Personal/korgis/.venv/bin/python" "$(command -v python3)"; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import yaml, fastapi, uvicorn' >/dev/null 2>&1; then
    python="$candidate"; break
  fi
done
if [[ -z "$python" ]]; then
  command -v uv >/dev/null || { echo "uv unavailable"; exit 2; }
  scratch="$(mktemp -d "${RUNNER_TEMP:-/tmp}/loyal-http-smoke.XXXXXX")"
  trap 'rm -rf "$scratch"' EXIT
  export UV_CACHE_DIR="$scratch/uv-cache"
  export UV_PYTHON_INSTALL_DIR="$scratch/python"
  # Only HTTP/backend-neutral dependencies from the exact lock. The resident
  # llama-server adapter does not import llama-cpp-python or need a second build.
  uv export --frozen --no-dev --no-emit-project --no-emit-package llama-cpp-python \
    --format requirements-txt --output-file "$scratch/requirements.txt"
  uv venv --python 3.12 "$scratch/venv"
  uv pip sync --no-build --python "$scratch/venv/bin/python" "$scratch/requirements.txt"
  python="$scratch/venv/bin/python"
fi
unset LOCAL_LLM_REGISTRY_PATHS
PYTHONPATH="$PWD/src" "$python" - <<'PY'
import json, logging, pathlib, socket, time, urllib.error, urllib.request
from local_llm_server import serve
from local_llm_server.runtime_provisioning import resolve_runtime_binary, LOYAL_RECIPE, _digest
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
binary=resolve_runtime_binary("loyal-6gb", LOYAL_RECIPE)
artifact=pathlib.Path.home()/".lmstudio/models/LoyalAI/loyal-6gb/loyal-6gb.gguf"
assert _digest(artifact)=="fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079", "Unexpected model digest"
print("LOYAL_MODEL_SHA256_VERIFIED", flush=True)
for port in (17835, 17891):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",port))
base="http://127.0.0.1:17835"
def request(path, payload=None, timeout=30):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(base+path,data=data,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.load(response)
handle=None
try:
    before=time.monotonic()
    handle=serve(model="loyal-6gb",host="127.0.0.1",port=17835,background=True,
                 no_download=True,enable_admin_api=True,llama_server_port=17891,
                 startup_timeout=240)
    deadline=time.monotonic()+15
    while True:
        try:
            request("/health",timeout=2);break
        except (OSError,ValueError):
            if time.monotonic()>deadline: raise
            time.sleep(.5)
    print("LOYAL_KORGIS_HEALTH_OK", "startup_s="+str(round(time.monotonic()-before,2)),flush=True)
    identity=request("/v1/runtime/identity")
    rendered=json.dumps(identity)
    print("LOYAL_RUNTIME_IDENTITY", "recipe_present="+str(LOYAL_RECIPE in rendered),
          "binary_sha_present="+str(_digest(binary) in rendered),flush=True)
    assert LOYAL_RECIPE in rendered and _digest(binary) in rendered, "Managed identity missing"
    before=time.monotonic()
    response=request("/v1/chat/completions",{
       "model":"loyal-6gb","messages":[{"role":"user","content":"Return a JSON object with answer equal to 42."}],
       "temperature":0,"max_tokens":128,"enable_thinking":False,"response_format":{"type":"json_object"}
    },timeout=180)
    choice=response["choices"][0]["message"]
    answer=json.loads(choice["content"])
    assert answer.get("answer")==42, "Unexpected structured output"
    assert not choice.get("reasoning_content"), "Unexpected thinking content"
    print("LOYAL_KORGIS_JSON_SMOKE_OK", "elapsed_s="+str(round(time.monotonic()-before,2)), "usage="+json.dumps(response.get("usage",{})),flush=True)
finally:
    if handle is not None:
        handle.shutdown()
        print("LOYAL_KORGIS_SHUTDOWN",flush=True)
PY
