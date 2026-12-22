#!/usr/bin/env bash
# One-shot read-only Loyal publisher/runtime provenance probe; no code execution or build.
set -euo pipefail
python3 - <<'PY'
import hashlib, json, pathlib, platform, shutil, urllib.request
print("platform:", platform.system(), platform.machine())
for command in ("git", "cmake", "clang"):
    print(command, bool(shutil.which(command)))
root = pathlib.Path.home()/".lmstudio/models/LoyalAI/loyal-6gb"
for name in ("loyal-6gb.gguf", "runtime/llama-cpp-explicit-post.patch", "runtime/llama-cpp-base-commit.txt"):
    p = root/name
    print(name, "present:", p.is_file())
    if p.is_file():
        print("size:", p.stat().st_size)
        if name.endswith(".patch"):
            print("local patch SHA256:", hashlib.sha256(p.read_bytes()).hexdigest())
        if name.endswith(".txt"):
            print("local base:", p.read_text().strip()[:80])
def get(url, limit):
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = resp.read(limit+1)
    if len(data)>limit: raise ValueError("response too large")
    return data
try:
    meta=json.loads(get("https://huggingface.co/api/models/LoyalAI/loyal-6gb", 2000000))
    rev=meta["sha"]
    import re
    if not re.fullmatch(r"[a-f0-9]{40}",rev): raise ValueError("bad revision")
    print("publisher revision:", rev)
    url="https://huggingface.co/LoyalAI/loyal-6gb/resolve/"+rev+"/runtime/"
    patch=get(url+"llama-cpp-explicit-post.patch", 2000000)
    print("publisher patch SHA256:", hashlib.sha256(patch).hexdigest())
    print("publisher base:", get(url+"llama-cpp-base-commit.txt", 1024).decode().strip()[:80])
    print("publisher patch changed files:", [line.decode(errors="replace")[:200] for line in patch.splitlines() if line.startswith(b"diff --git ")][:50])
except Exception as exc:
    print("publisher check unavailable:", type(exc).__name__)
PY
