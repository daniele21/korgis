"""Run in a fresh virtual environment after installing the candidate wheel."""
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys

import llama_cpp
from llama_cpp import LlamaDiskCache, LlamaRAMCache


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    dist = distribution("llama-cpp-python")
    require(dist.version == "0.3.36+korgis.nodiskcache1", "wrong candidate version")
    require(llama_cpp.__version__ == dist.version, "binding metadata/version mismatch")
    require(not any("diskcache" in value.lower() for value in (dist.requires or [])),
            "candidate still requires vulnerable dependency")
    require(find_spec("diskcache") is None, "fresh environment contains diskcache")
    require("diskcache" not in sys.modules, "diskcache imported")
    require(bool(llama_cpp.llama_print_system_info()), "native binding unavailable")
    cache = LlamaRAMCache(capacity_bytes=8)
    first = SimpleNamespace(llama_state_size=4)
    second = SimpleNamespace(llama_state_size=5)
    cache[(1, 2)] = first
    require(cache[(1, 2, 3)] is first, "RAM cache prefix mismatch")
    cache[(3, 4)] = second
    require((1, 2) not in cache and cache[(3, 4)] is second, "RAM cache eviction mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "must-not-be-created"
        try:
            LlamaDiskCache(cache_dir=str(target))
        except NotImplementedError:
            pass
        else:
            raise RuntimeError("disk cache unexpectedly enabled")
        require(not target.exists(), "disk cache created files")
    print("PASS: wheel metadata, native binding import, RAM cache and disabled disk cache")
    print("Synthetic compatibility only; no real inference or Korgis dependency replacement.")


if __name__ == "__main__":
    main()
