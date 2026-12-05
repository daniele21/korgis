"""Shared synthetic GGUF shard factories; no external model or network."""
import struct

import pytest


def _s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _part(path, index, entries, *, count=3, rows=8, layers=1):
    kv = [
        ("general.architecture", 8, _s("qwen4exp")),
        ("split.no", 2, struct.pack("<H", index)),
        ("split.count", 2, struct.pack("<H", 2)),
        ("split.tensors.count", 5, struct.pack("<i", count)),
        ("qwen4exp.expert_count", 4, struct.pack("<I", 8)),
        ("qwen4exp.expert_used_count", 4, struct.pack("<I", 2)),
        ("qwen4exp.block_count", 4, struct.pack("<I", layers)),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kv))
    for key, kind, value in kv:
        header += _s(key) + struct.pack("<I", kind) + value
    offset = 0
    for name in entries:
        dims = (256, rows) if name == "per_layer_token_embd.weight" else (
            (2, 256, 8) if "down_exps." in name else
            (256, 4, 8) if "gate_up_exps." in name else
            (256, 2, 8) if "_exps." in name else (256, 2)
        )
        size = 2
        for dim in dims:
            size *= dim
        header += _s(name) + struct.pack("<I", len(dims)) + struct.pack(
            "<" + "Q" * len(dims), *dims
        ) + struct.pack("<IQ", 1, offset)
        offset += size
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate((len(header) + 31) // 32 * 32 + offset)


def _bundle(tmp_path, *, rows=8, wrong_count=False, duplicate=False):
    first = tmp_path / "private-00001-of-00002.gguf"
    second = tmp_path / "private-00002-of-00002.gguf"
    _part(first, 0, ["per_layer_token_embd.weight", "blk.0.ffn_gate_exps.weight"],
          rows=rows, count=4 if wrong_count else 3)
    _part(second, 1, ["per_layer_token_embd.weight" if duplicate else "token_embd.weight"])
    return first, second


@pytest.fixture
def qwen4_part():
    return _part


@pytest.fixture
def qwen4_bundle():
    return _bundle
