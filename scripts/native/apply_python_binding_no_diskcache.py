"""Isolated llama-cpp-python remediation candidate for Korgis issue #286.

Only a disposable, exact upstream checkout is accepted. Keep the upstream
class symbol for import compatibility, but disable unsupported disk caching
rather than replacing unsafe serialization with untested object conversion.
This does not change Korgis's dependency lock or approve a replacement wheel.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PIN = "1652066e0af45f2313b339670ef9555e8a54e545"
VERSION = "0.3.36+korgis.nodiskcache1"


def _replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError("unexpected upstream source anchor")
    return text.replace(old, new)


def apply(source: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("clean pinned upstream checkout required")
    project = source / "pyproject.toml"
    cache = source / "llama_cpp" / "llama_cache.py"
    init = source / "llama_cpp" / "__init__.py"
    updated_project = _replace(project.read_text(encoding="utf-8"),
                               '    "diskcache>=5.6.1",\n', "")
    updated_init = _replace(init.read_text(encoding="utf-8"),
                            '__version__ = "0.3.36"', f'__version__ = "{VERSION}"')
    original = _replace(cache.read_text(encoding="utf-8"), "import diskcache\n", "")
    marker = "class LlamaDiskCache(BaseLlamaCache):"
    if original.count(marker) != 1:
        raise ValueError("unexpected upstream cache class")
    prefix, old_class = original.split(marker)
    if not old_class.rstrip().endswith('print("LlamaDiskCache.__setitem__: trim", file=sys.stderr)'):
        raise ValueError("unexpected upstream disk-cache implementation")
    prefix = _replace(prefix, "import sys\n", "")
    updated_cache = prefix + '''class LlamaDiskCache(BaseLlamaCache):
    """Disk caching is intentionally unsupported by this Korgis candidate."""

    def __init__(
        self, cache_dir: str = ".cache/llama_cache", capacity_bytes: int = (2 << 30)
    ):
        raise NotImplementedError("Disk prompt caching is disabled in this build")

    @property
    def cache_size(self):
        raise NotImplementedError("Disk prompt caching is disabled in this build")

    def __getitem__(self, key):
        raise NotImplementedError("Disk prompt caching is disabled in this build")

    def __contains__(self, key):
        raise NotImplementedError("Disk prompt caching is disabled in this build")

    def __setitem__(self, key, value):
        raise NotImplementedError("Disk prompt caching is disabled in this build")
'''
    project.write_text(updated_project, encoding="utf-8")
    cache.write_text(updated_cache, encoding="utf-8")
    init.write_text(updated_init, encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "diff", "--check"], check=True)
    print(f"Prepared experimental binding {VERSION} from {PIN}; lock unchanged.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: apply_python_binding_no_diskcache.py CLEAN_UPSTREAM")
    apply(Path(sys.argv[1]).resolve())
