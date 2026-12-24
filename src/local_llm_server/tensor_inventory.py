"""Bounded read-only tensor metadata inventory for GGUF v3 and SafeTensors.

GGUF header reader adapted from dev@981d422 moe_gguf_inventory.py. Serialized
payload sizes are not device allocations, measured residency, or load permission.
No tensor data is intentionally read, hashed, mmap'ed or loaded by an engine.
"""
from __future__ import annotations

import json
import os
import stat
import struct
from math import prod
from pathlib import Path
from typing import BinaryIO

_MAX_HEADER = 128 * 1024**2
_MAX_ENTRIES = 100_000
_MAX_ARRAY = 2_000_000
_MAX_STRING = 1024**2
# GGML_QUANT_SIZES from pinned llama.cpp 1248fd8; unknown types fail closed.
_QUANT = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20),
          6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 40),
          10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
          14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
          18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
          22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2),
          26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
          34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18)}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_DTYPES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
           "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4,
           "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}


class InventoryError(ValueError):
    """Bounded diagnostic reason without a local path."""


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



def _summarize(spans, counts, data_bytes, *, contiguous=False):
    end = 0
    total = 0
    largest = 0
    for start, stop in sorted(spans):
        if start < end or stop > data_bytes or (contiguous and start != end):
            raise InventoryError("invalid_tensor_payload_span")
        size = stop - start
        total += size
        largest = max(largest, size)
        end = stop
    if contiguous and end != data_bytes:
        raise InventoryError("unindexed_payload")
    return {"tensor_count": len(spans), "tensor_payload_bytes": total,
            "largest_tensor_bytes": largest, "tensor_types": counts}


def _gguf(stream: BinaryIO, file_bytes: int):
    h = _Header(stream, file_bytes)
    if h.read(4) != b"GGUF" or h.number("I") != 3:
        raise InventoryError("unsupported_gguf_format")
    n, m = h.number("Q"), h.number("Q")
    if not 0 < n <= _MAX_ENTRIES or m > _MAX_ENTRIES:
        raise InventoryError("entry_limit_exceeded")
    metadata = {}
    seen = set()
    for _ in range(m):
        key, kind = h.string(), h.number("I")
        if key in seen:
            raise InventoryError("duplicate_metadata_key")
        seen.add(key)
        keep = key in {"general.alignment", "split.count", "split.no"}
        if keep and kind not in {0, 2, 4, 10}:
            raise InventoryError("invalid_required_metadata_type")
        value = h.value(kind, keep)
        if keep:
            metadata[key] = value
    if metadata.get("split.count", 1) != 1 or metadata.get("split.no", 0) != 0:
        raise InventoryError("split_gguf_unsupported")
    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
        raise InventoryError("invalid_alignment")
    spans, counts, names = [], {}, set()
    for _ in range(n):
        name, ndim = h.string(), h.number("I")
        if name in names or not 1 <= ndim <= 4:
            raise InventoryError("invalid_tensor_descriptor")
        names.add(name)
        dims = tuple(h.number("Q") for _ in range(ndim))
        kind, offset = h.number("I"), h.number("Q")
        if kind not in _QUANT:
            raise InventoryError("unsupported_tensor_quantization")
        block, size = _QUANT[kind]
        if not all(dims) or dims[0] % block or offset % alignment:
            raise InventoryError("invalid_tensor_shape_or_alignment")
        span = (dims[0] // block) * prod(dims[1:]) * size
        spans.append((offset, offset + span))
        key = str(kind)
        counts[key] = counts.get(key, 0) + 1
    start = (stream.tell() + alignment - 1) // alignment * alignment
    if start > file_bytes:
        raise InventoryError("truncated_header")
    return _summarize(spans, counts, file_bytes - start)


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise InventoryError("duplicate_json_key")
        out[key] = value
    return out


def _safetensors(stream: BinaryIO, file_bytes: int):
    h = _Header(stream, file_bytes)
    length = h.number("Q")
    if not 2 <= length <= _MAX_HEADER - 8:
        raise InventoryError("invalid_safetensors_header_size")
    try:
        tensors = json.loads(h.read(length), object_pairs_hook=_unique_pairs)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InventoryError("invalid_safetensors_header") from exc
    if not isinstance(tensors, dict) or len(tensors) > _MAX_ENTRIES:
        raise InventoryError("invalid_tensor_table")
    spans, counts = [], {}
    for name, value in tensors.items():
        if name == "__metadata__":
            continue
        if not isinstance(value, dict):
            raise InventoryError("invalid_tensor_descriptor")
        dtype, shape, offsets = value.get("dtype"), value.get("shape"), value.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _DTYPES:
            raise InventoryError("unsupported_tensor_dtype")
        if (not isinstance(shape, list) or len(shape) > 16
                or any(type(x) is not int or x < 0 for x in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int or x < 0 for x in offsets)):
            raise InventoryError("invalid_tensor_descriptor")
        start, stop = offsets
        if stop - start != prod(shape) * _DTYPES[dtype]:
            raise InventoryError("invalid_tensor_size")
        spans.append((start, stop))
        counts[dtype] = counts.get(dtype, 0) + 1
    if not spans:
        raise InventoryError("empty_tensor_table")
    return _summarize(spans, counts, file_bytes - 8 - length, contiguous=True)


def inspect_tensor_file(path: Path) -> dict:
    report = {"format": path.suffix.lower().lstrip("."), "status": "unavailable",
              "file_bytes": None, "tensor_payload_bytes": None,
              "artifact_identity_verified": False, "source": "metadata_only"}
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise InventoryError("regular_file_required")
        with path.open("rb", buffering=0) as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise InventoryError("regular_file_required")
            report["file_bytes"] = before.st_size
            if report["format"] == "gguf":
                inventory = _gguf(stream, before.st_size)
            elif report["format"] == "safetensors":
                inventory = _safetensors(stream, before.st_size)
            else:
                raise InventoryError("unsupported_artifact_format")
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise InventoryError("artifact_changed_during_inventory")
        report.update(inventory, status="described")
    except InventoryError as exc:
        report["reason"] = str(exc)
    except (OSError, OverflowError, ValueError):
        report["reason"] = "artifact_unavailable_or_invalid"
    return report
