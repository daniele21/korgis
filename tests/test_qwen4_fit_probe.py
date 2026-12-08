from __future__ import annotations

import pytest

from local_llm_server.qwen4_fit_probe import parse_fit_rows, probe


def test_native_fit_rows_preserve_device_categories():
    rows = parse_fit_rows("MTL0 21000 512 128\nHost 450 16 32\n")
    assert rows[0]["device"] == "MTL0"
    assert rows[0]["model_estimate_bytes"] == 21000 * 1024**2
    assert rows[1]["context_estimate_bytes"] == 16 * 1024**2


@pytest.mark.parametrize("output", [
    "Host 1 2 3\n", "MTL0 1 2 3\nHost 1 2 3\nHost 1 2 3\n",
    "MTL0 -1 2 3\nHost 1 2 3\n", "/private/file 1 2 3\nHost 1 2 3\n",
])
def test_bad_native_output_is_rejected(output):
    with pytest.raises(ValueError):
        parse_fit_rows(output)


def test_native_fit_requires_verified_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    monkeypatch.setenv("LOCAL_LLM_ARTIFACT_VERIFICATION_DIR", str(tmp_path / "empty"))
    report = probe(tmp_path / "not-present.gguf", tmp_path, ctx_size=1024)
    assert report["status"] == "blocked"
    assert report["reason"] == "verified_qwen4_bundle_required"
    assert report["load_authorized"] is False
    assert report["inference_exercised"] is False


def test_native_fit_preview_does_not_discount_shards(tmp_path, monkeypatch):
    from local_llm_server.qwen4_fit_probe import _admission_preview
    from local_llm_server.resources import ResourceValue, ResourceValueSource, SystemResourceSnapshot
    from types import SimpleNamespace

    monkeypatch.delenv("LOCAL_LLM_MEMORY_LIMIT_GIB", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MEMORY_LIMIT_BYTES", raising=False)
    first = tmp_path / "demo-00001-of-00002.gguf"
    second = tmp_path / "demo-00002-of-00002.gguf"
    first.write_bytes(b"a" * 100)
    second.write_bytes(b"b" * 200)
    measured = ResourceValueSource.MEASURED
    observation = SystemResourceSnapshot(0.0, "darwin",
        ResourceValue(32 * 1024**3, measured, "bytes"),
        ResourceValue(4 * 1024**3, measured, "bytes"))
    rows = parse_fit_rows("MTL0 1 2 3\nHost 1 0 1\n")
    result = _admission_preview(first, rows, SimpleNamespace(snapshot=lambda: observation))
    assert result["estimate_bytes"] == 300 + 6 * 1024**2
    assert result["decision"] == "reject"
    assert result["load_authorized"] is False
    assert result["resident_discount_applied"] is False
    assert result["envelope"]["complete"] is False
    cached = _admission_preview(first, rows, SimpleNamespace(snapshot=lambda: observation),
                                moe_cache_mib=1024)
    assert cached["estimate_bytes"] == result["estimate_bytes"] + 1024**3
    assert cached["decision"] == "reject"
    assert cached["load_authorized"] is False


@pytest.mark.parametrize("placement,cache,expected", [
    ("metal", 0, []),
    ("cpu", 0, ["--cpu-moe"]),
    ("cpu", 1024, ["--cpu-moe", "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0"]),
    ("cpu", 2048, ["--cpu-moe", "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"]),
])
def test_native_fit_placement_diagnostic_args(placement, cache, expected):
    from local_llm_server.qwen4_fit_probe import _placement_args

    assert _placement_args(placement, cache) == expected


@pytest.mark.parametrize("placement,cache", [
    ("metal", 1024), ("cpu", -1), ("cpu", True), ("cpu", 4096), ("unknown", 0),
])
def test_native_fit_rejects_unreviewed_cache_combinations(placement, cache):
    from local_llm_server.qwen4_fit_probe import _placement_args

    with pytest.raises(ValueError):
        _placement_args(placement, cache)


def test_full_fit_preserves_unassigned_buffer_types_and_exact_bytes():
    from local_llm_server.qwen4_fit_probe import estimate_coverage, parse_full_fit_rows

    rows = parse_full_fit_rows(
        "korgis-fit-buffers-v1\tbytes\n"
        "device\tMTL0\t2559574016\t275775488\t159383552\n"
        "host\tHost\t14151581696\t0\t34603008\n"
        "buffer\tCPU_REPACK\t16700000000\t0\t0\n"
    )
    assert rows[-1]["kind"] == "buffer"
    assert rows[-1]["model_estimate_bytes"] == 16700000000
    coverage = estimate_coverage(rows, 35173580288, full=True)
    assert coverage["reported_model_buffer_bytes"] == 33411155712
    assert coverage["payload_minus_reported_model_bytes"] == 1762424576
    assert coverage["native_effective_load_mode"] == "none_for_no_alloc"
    assert coverage["admission_discount_allowed"] is False


@pytest.mark.parametrize("output", [
    "MTL0 1 2 3\nHost 1 2 3\n",
    "korgis-fit-buffers-v1\tbytes\ndevice\tMTL0\t1\t2\t3\nbuffer\tCPU\t1\t2\t3\n",
    "korgis-fit-buffers-v1\tbytes\ndevice\tMTL0\t1\t2\t3\nhost\tHost\t1\t2\t3\n"
    "buffer\t/private/name\t1\t2\t3\n",
])
def test_full_fit_rejects_bad_rows(output):
    from local_llm_server.qwen4_fit_probe import parse_full_fit_rows

    with pytest.raises(ValueError):
        parse_full_fit_rows(output)


def test_operator_legacy_fit_gap_is_not_resident_discount():
    from local_llm_server.qwen4_fit_probe import estimate_coverage

    rows = parse_fit_rows("MTL0 2441 263 152\nHost 13496 0 33\n")
    coverage = estimate_coverage(rows, 35173580288, full=False)
    assert coverage["payload_minus_reported_model_bytes"] > 16 * 1024**3
    assert coverage["unassigned_buffer_types_included"] is False
    assert coverage["physical_residency_measured"] is False
    assert coverage["admission_discount_allowed"] is False
