"""Bounded GGUF v3 header and tensor metadata reader (no tensor payload reads).

Tensor block sizes follow the official llama.cpp v1.1.1 gguf constants.
The reader is intentionally a diagnostic, not a general model validator.
"""
from __future__ import annotations

import os
import stat
import struct
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import BinaryIO

from .gguf_artifacts import gguf_shard_paths

_MAX_HEADER = 128 * 1024**2
_MAX_ENTRIES = 100_000
_MAX_ARRAY = 2_000_000
_MAX_STRING = 1024**2
# GGML block size and serialized bytes: v1.1.1 (1579b02).
_QUANT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),
          6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 40),
          10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
          14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
          18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
          22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2),
          26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
          34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
          41: (128, 18), 42: (64, 18), 43: (1, 1)}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

class InventoryError(ValueError):
    """Bounded reason code; never contains an artifact path or raw metadata."""


class _Header:
    def __init__(self, stream: BinaryIO, file_bytes: int):
        self.stream = stream
        self.limit = min(file_bytes, _MAX_HEADER)

    def _bound(self, size: int) -> None:
        if size < 0 or self.stream.tell() + size > self.limit:
            raise InventoryError("header_truncated_or_limit_exceeded")

    def read(self, size: int) -> bytes:
        self._bound(size)
        data = self.stream.read(size)
        if len(data) != size:
            raise InventoryError("header_truncated_or_limit_exceeded")
        return data

    def skip(self, size: int) -> None:
        self._bound(size)
        self.stream.seek(size, os.SEEK_CUR)

    def number(self, fmt: str):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self, retain: bool = True):
        size = self.number("Q")
        if size > _MAX_STRING:
            raise InventoryError("string_limit_exceeded")
        if not retain:
            self.skip(size)
            return None
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InventoryError("invalid_metadata_encoding") from exc

    def value(self, kind: int, retain: bool = False):
        if kind in _SCALARS:
            if retain:
                return self.number(_SCALARS[kind])
            self.skip(struct.calcsize("<" + _SCALARS[kind]))
        elif kind == 8:
            return self.string(retain)
        elif kind == 9:
            if retain:
                raise InventoryError("invalid_required_metadata_type")
            item_kind, count = self.number("I"), self.number("Q")
            if count > _MAX_ARRAY:
                raise InventoryError("array_limit_exceeded")
            if item_kind in _SCALARS:
                self.skip(count * struct.calcsize("<" + _SCALARS[item_kind]))
            elif item_kind == 8:
                for _ in range(count):
                    self.string(False)
            else:
                raise InventoryError("unsupported_metadata_type")
        else:
            raise InventoryError("unsupported_metadata_type")
        return None



@dataclass(frozen=True, slots=True)
class TensorMetadata:
    name: str
    dims: tuple[int, ...]
    kind: int
    nbytes: int
    file_offset: int


@dataclass(frozen=True, slots=True)
class GgufHeader:
    metadata: dict
    tensors: tuple[TensorMetadata, ...]
    file_bytes: int


def parse_header(stream: BinaryIO, file_bytes: int, keys: set[str]) -> GgufHeader:
    header = _Header(stream, file_bytes)
    if header.read(4) != b"GGUF" or header.number("I") != 3:
        raise InventoryError("unsupported_gguf_format")
    tensor_count, metadata_count = header.number("Q"), header.number("Q")
    if not 0 < tensor_count <= _MAX_ENTRIES or metadata_count > _MAX_ENTRIES:
        raise InventoryError("entry_limit_exceeded")

    metadata: dict = {}
    seen_keys: set[str] = set()
    for _ in range(metadata_count):
        key, kind = header.string(), header.number("I")
        if key in seen_keys:
            raise InventoryError("duplicate_metadata_key")
        seen_keys.add(key)
        if key in keys:
            if kind not in ({8} if key == "general.architecture" else {0, 2, 4, 5, 10}):
                raise InventoryError("invalid_required_metadata_type")
            metadata[key] = header.value(kind, True)
        else:
            header.value(kind)

    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
        raise InventoryError("invalid_alignment")

    spans: list[tuple[int, int]] = []
    names: set[str] = set()
    tensors: list[TensorMetadata] = []
    for _ in range(tensor_count):
        name, ndim = header.string(), header.number("I")
        if name in names:
            raise InventoryError("duplicate_tensor_name")
        names.add(name)
        if not 1 <= ndim <= 4:
            raise InventoryError("invalid_tensor_shape")
        dims = tuple(header.number("Q") for _ in range(ndim))
        kind, offset = header.number("I"), header.number("Q")
        if kind not in _QUANT:
            raise InventoryError("unsupported_tensor_quantization")
        block, block_bytes = _QUANT[kind]
        if not all(dims) or dims[0] % block:
            raise InventoryError("invalid_tensor_shape")
        nbytes = (dims[0] // block) * prod(dims[1:]) * block_bytes
        if offset % alignment or offset + nbytes > file_bytes:
            raise InventoryError("invalid_tensor_span")
        spans.append((offset, offset + nbytes))
        tensors.append(TensorMetadata(name, dims, kind, nbytes, offset))

    data_start = (stream.tell() + alignment - 1) // alignment * alignment
    end = 0
    for start, stop in sorted(spans):
        if start < end or data_start + stop > file_bytes:
            raise InventoryError("overlapping_or_truncated_tensor_payload")
        end = stop

    absolute = tuple(TensorMetadata(t.name, t.dims, t.kind, t.nbytes,
                                    data_start + t.file_offset) for t in tensors)
    return GgufHeader(metadata, absolute, file_bytes)


def file_header(path: Path, keys: set[str]) -> GgufHeader:
    if not stat.S_ISREG(path.stat().st_mode):
        raise InventoryError("regular_file_required")
    with path.open("rb", buffering=0) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise InventoryError("regular_file_required")
        result = parse_header(stream, before.st_size, keys)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise InventoryError("artifact_changed_during_inventory")
    return result


def bundle_headers(path: Path, keys: set[str] | None = None) -> tuple[GgufHeader, ...]:
    """Validate numbered shard membership and complete cross-shard tensor count."""
    paths = gguf_shard_paths(path)
    wanted = {"general.architecture", "general.alignment", "split.no",
              "split.count", "split.tensors.count", *(keys or ())}
    headers = tuple(file_header(part, wanted) for part in paths)
    if sum(len(h.tensors) for h in headers) > _MAX_ENTRIES:
        raise InventoryError("bundle_tensor_limit_exceeded")
    first = headers[0].metadata
    architecture = first.get("general.architecture")
    if not architecture:
        raise InventoryError("missing_architecture")
    names: set[str] = set()
    for i, header in enumerate(headers):
        meta = header.metadata
        if meta.get("general.architecture", architecture) != architecture:
            raise InventoryError("shard_architecture_mismatch")
        if len(headers) > 1:
            if meta.get("split.no") != i or meta.get("split.count", len(headers)) != len(headers):
                raise InventoryError("shard_number_mismatch")
            if "split.tensors.count" in meta and meta["split.tensors.count"] != first.get("split.tensors.count"):
                raise InventoryError("shard_tensor_count_mismatch")
            if i == 0 and meta.get("split.count") != len(headers):
                raise InventoryError("shard_number_mismatch")
        elif meta.get("split.count", 1) != 1 or meta.get("split.no", 0) != 0:
            raise InventoryError("shard_number_mismatch")
        for tensor in header.tensors:
            if tensor.name in names:
                raise InventoryError("duplicate_tensor_across_shards")
            names.add(tensor.name)
    if len(headers) > 1 and first.get("split.tensors.count") != len(names):
        raise InventoryError("shard_tensor_count_mismatch")
    return headers
