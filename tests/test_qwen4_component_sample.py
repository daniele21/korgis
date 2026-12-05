from types import SimpleNamespace
import os

import pytest

from local_llm_server.qwen4_component_sample import (
    _CAP, _MIB, _check_stamp, _guard, read_sample, select_range,
)
from local_llm_server.artifact_identity import ArtifactShardStamp

_RESERVE = 2 * 1024**3


def observation(*, available=4 * 1024**3, swap=0, pressure="normal", footprint=100):
    return {"host": {"derived_pressure": pressure, "available_memory_source": "measured",
                     "available_memory_bytes": available, "swap_source": "measured",
                     "swap_used_bytes": swap},
            "process": {"process_physical_footprint_bytes": footprint,
                        "process_counter_epoch": 1, "process_pageins": 0,
                        "process_disk_read_bytes": 0}}


def test_read_real_bounded_payload(tmp_path):
    p = tmp_path / "sample"
    p.write_bytes(b"a" * (2 * _MIB))
    with p.open("rb") as f:
        out = read_sample(f.fileno(), 0, 2 * _MIB, observe=observation, reserve=_RESERVE)
    assert out["payload_bytes_read"] == 2 * _MIB
    assert out["physical_upper_bound"] is None
    assert out["sampled_peak_process_footprint_bytes"] == 100
    assert "payload" not in out


def test_reject_oversized_and_short_reads(tmp_path):
    p = tmp_path / "sample"
    p.write_bytes(b"a")
    with p.open("rb") as f:
        with pytest.raises(ValueError, match="invalid_sample_range"):
            read_sample(f.fileno(), 0, _CAP + 1, observe=observation, reserve=_RESERVE)
        with pytest.raises(ValueError, match="sample_short_read"):
            read_sample(f.fileno(), 0, 2, observe=observation, reserve=_RESERVE)


@pytest.mark.parametrize("bad", [
    observation(pressure="warning"), observation(available=_RESERVE),
    observation(swap=129 * _MIB),
])
def test_guard_stops_on_pressure_headroom_or_swap(bad):
    with pytest.raises(ValueError):
        _guard(bad, observation(), _RESERVE)


def test_stop_mid_read(tmp_path, monkeypatch):
    p = tmp_path / "sample"
    p.write_bytes(b"a" * (2 * _MIB))
    observations = iter([observation(), observation(pressure="warning")])
    calls = []
    original = os.pread

    def track(fd, size, offset):
        calls.append(size)
        return original(fd, size, offset)

    monkeypatch.setattr(os, "pread", track)
    with p.open("rb") as f, pytest.raises(ValueError, match="sample_host_headroom_unavailable"):
        read_sample(f.fileno(), 0, 2 * _MIB, observe=lambda: next(observations), reserve=_RESERVE)
    assert calls == [_MIB]


def test_range_selection():
    header = SimpleNamespace(file_bytes=20 * _MIB, tensors=[
        SimpleNamespace(name="token_embd.weight", nbytes=10 * _MIB, file_offset=64),
        SimpleNamespace(name="per_layer_token_embd.weight", nbytes=12 * _MIB, file_offset=128),
    ])
    data = {"ple_row_layout": {"row_stride_bytes": 1024, "row_count": 16,
                               "shard_index": 0, "file_offset_bytes": 128},
            "streaming_layout": {"layers": [{"layout": "separate", "ranges": {
                "down": {"shard_index": 0, "file_offset_bytes": 256,
                         "expert_stride_bytes": 9 * _MIB}}}]}}
    assert select_range("static_sample", data, [header]) == (0, 64, _CAP)
    assert select_range("ple_rows", data, [header]) == (0, 128, 8192)
    assert select_range("routed_expert_sample", data, [header]) == (0, 256, _CAP)
    data["ple_row_layout"]["file_offset_bytes"] = header.file_bytes
    with pytest.raises(ValueError, match="invalid_sample_range"):
        select_range("ple_rows", data, [header])


def test_descriptor_must_match_verified_stamp(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    stamp = ArtifactShardStamp.from_file(a, "a" * 64)
    with a.open("rb") as f:
        _check_stamp(f.fileno(), stamp)
    with b.open("rb") as f, pytest.raises(ValueError, match="sample_shard_changed"):
        _check_stamp(f.fileno(), stamp)
