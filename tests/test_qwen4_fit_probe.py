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
