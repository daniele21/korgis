"""Canonical local GGUF numbered-file discovery; no downloads or payload I/O."""
from __future__ import annotations

import re
import stat
from pathlib import Path

_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)
_MAX_SHARDS = 64


def is_numbered_gguf(path: str | Path) -> bool:
    return _SPLIT.fullmatch(Path(path).name) is not None


def gguf_shard_paths(path: str | Path) -> tuple[Path, ...]:
    """The first shard is authoritative; never glob unrelated GGUF/projectors."""
    first = Path(path).expanduser().absolute()
    match = _SPLIT.fullmatch(first.name)
    if match is None:
        paths = (first,)
    else:
        prefix, index, count = match.groups()
        total = int(count)
        if int(index) != 1 or not 1 <= total <= _MAX_SHARDS:
            raise ValueError("invalid_gguf_first_shard_or_count")
        suffix = first.suffix
        paths = tuple(first.with_name(f"{prefix}-{i:05d}-of-{total:05d}{suffix}")
                      for i in range(1, total + 1))
    seen = set()
    for candidate in paths:
        try:
            info = candidate.stat()
        except OSError as exc:
            raise ValueError("gguf_shard_missing_or_unavailable") from exc
        identity = (info.st_dev, info.st_ino)
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0 or identity in seen:
            raise ValueError("gguf_shard_invalid_or_duplicate")
        seen.add(identity)
    return paths


def gguf_bundle_disk_bytes(path: str | Path) -> int:
    return sum(part.stat().st_size for part in gguf_shard_paths(path))
