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


def test_static_ramp_admission_and_cleanup(tmp_path, monkeypatch):
    from local_llm_server import qwen4_component_sample as sample
    from local_llm_server.resource_manager import ResourceManager
    from local_llm_server.resources import ResourceBudget, ResourceValue, ResourceValueSource, SystemResourceSnapshot

    def snapshot():
        def measured(n):
            return ResourceValue(n, ResourceValueSource.MEASURED, "bytes")
        return SystemResourceSnapshot(captured_at_monotonic=0.0, platform="darwin",
            total_memory_bytes=measured(32*1024**3), available_memory_bytes=measured(8*1024**3),
            accelerator_memory_bytes=ResourceValue.unavailable("bytes"),
            process_rss_bytes=measured(0))

    monkeypatch.setattr(sample, "_RAMP_STAGES", (8, 32, 128, 256))
    monkeypatch.setattr(sample, "_RAMP_CAP", 256)
    monkeypatch.setattr(sample, "_CAP", 8)
    p = tmp_path / "weights"
    p.write_bytes(b"a" * 256)
    for budget, expected, stop in ((1000, 256, "completed"), (48, 32, "admission_refused")):
        manager = ResourceManager(ResourceBudget(budget), host_observer=SimpleNamespace(snapshot=snapshot))
        with p.open("rb") as f:
            report = sample.read_static_ramp(((0, 0, 256),), {0: f.fileno()},
                manager=manager, observe=observation, reserve=_RESERVE)
        assert report["payload_bytes_read"] == expected
        assert report["stop_reason"] == stop
        assert report["ledger_empty"] is True
        assert report["after_release"] is not None
        assert report["physical_upper_bound"] is None
        assert not manager.snapshot()


def test_static_ramp_excludes_ple_experts_and_caps(monkeypatch):
    from local_llm_server import qwen4_component_sample as sample
    monkeypatch.setattr(sample, "_RAMP_CAP", 16)
    header = SimpleNamespace(file_bytes=100, tensors=[
        SimpleNamespace(name="per_layer_token_embd.weight", nbytes=20, file_offset=0),
        SimpleNamespace(name="blk.0.ffn_down_exps.weight", nbytes=20, file_offset=20),
        SimpleNamespace(name="output.weight", nbytes=8, file_offset=40),
        SimpleNamespace(name="token_embd.weight", nbytes=20, file_offset=48),
    ])
    assert sample._static_ranges([header]) == ((0, 40, 8), (0, 48, 8))


def test_bundle_diagnostic_distinguishes_stale_and_wrong_manifest(tmp_path, monkeypatch):
    from local_llm_server import qwen4_component_sample as sample
    first = tmp_path / "weights-00001-of-00002.gguf"
    second = tmp_path / "weights-00002-of-00002.gguf"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    monkeypatch.setattr(sample, "load_registry", lambda: {
        "models_dir": tmp_path, "models": {"qwen4-35b-a3b-ud-q4km": {"model_id": sample._MODEL_ID}}})
    monkeypatch.setattr(sample, "resolve_registry_model", lambda *a: SimpleNamespace(
        downloaded=True, local_path=first))
    receipt = SimpleNamespace(artifact_path=str(first), sha256="a"*64, shards=(1, 2),
                              matches_file=lambda p: True)
    store = SimpleNamespace(load=lambda _: receipt)
    good, result = sample.inspect_local_bundle(store, "a"*64)
    assert result is receipt and good["registry_matches_receipt"] is True
    assert good["registry_shard_sizes_bytes"] == [1, 1]
    bad, result = sample.inspect_local_bundle(store, "b"*64)
    assert result is None and bad["reason"] == "receipt_manifest_differs_from_expected"
    receipt.matches_file = lambda p: False
    stale, result = sample.inspect_local_bundle(store, "a"*64)
    assert result is None and stale["reason"] == "receipt_stamp_stale"
    assert str(tmp_path) not in str(stale)
    second.unlink()
    missing, result = sample.inspect_local_bundle(store, "a"*64)
    assert result is None and missing["reason"] == "receipt_shard_missing"


def test_extended_ramp_fixed_cap_and_partial_refusal(tmp_path, monkeypatch):
    from local_llm_server import qwen4_component_sample as sample
    from local_llm_server.resource_manager import ResourceManager
    from local_llm_server.resources import ResourceBudget, ResourceValue, ResourceValueSource, SystemResourceSnapshot

    assert sample._EXTENDED_STAGES[-3:] == (512 * _MIB, 1024 * _MIB, 2048 * _MIB)
    assert sample._RAMP_CAP == 256 * _MIB
    monkeypatch.setattr(sample, "_CAP", 8)
    def measured(n):
        return ResourceValue(n, ResourceValueSource.MEASURED, "bytes")
    snapshot = SystemResourceSnapshot(captured_at_monotonic=0.0, platform="darwin",
        total_memory_bytes=measured(32*1024**3), available_memory_bytes=measured(8*1024**3),
        accelerator_memory_bytes=ResourceValue.unavailable("bytes"), process_rss_bytes=measured(0))
    p = tmp_path / "weights"
    p.write_bytes(b"a" * 2048)
    stages = (8, 32, 128, 256, 512, 1024, 2048)
    manager = ResourceManager(ResourceBudget(800), host_observer=SimpleNamespace(snapshot=lambda: snapshot))
    with p.open("rb") as f:
        out = sample.read_static_ramp(((0, 0, 2048),), {0: f.fileno()},
            manager=manager, observe=observation, reserve=_RESERVE, stages=stages)
    assert out["payload_bytes_read"] == 512
    assert out["stop_reason"] == "admission_refused"
    assert out["sampled_peak_process_footprint_bytes"] == 100
    assert out["ledger_empty"]
    assert not manager.snapshot()
    with pytest.raises(ValueError, match="invalid_ramp_scope"):
        sample.read_static_ramp(((0, 0, 2048),), {}, manager=manager,
            observe=observation, reserve=_RESERVE, stages=(2048, 512))
