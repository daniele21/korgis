"""Candidate build identity is distinct from the official source release."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "candidate_identity", Path(__file__).resolve().parents[1] / "scripts/native/record_qwen4_candidate.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_UPSTREAM = "1579b02545274244eb159d204218d8dfab37baf0"
_PATCHED = "a" * 40


def _fixture(tmp_path, commit=_PATCHED, flags=True):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = bin_dir / "llama-server-qwen4-experimental"
    help_text = ("--load-mode --lazy-mode --cpu-moe --no-repack "
                 "--moe-cache-mib --moe-cache-cpu-share --parallel") if flags else "--parallel"
    binary.write_text(
        f'#!/bin/sh\ncase "$1" in\n'
        f'--version) echo "version: 1.1.1 (build 2, commit {commit})";;\n'
        f'--help) echo "{help_text}";;\n'
        '*) exit 1;;\nesac\n',
        encoding="utf-8",
    )
    binary.chmod(0o700)
    (bin_dir / "korgis-qwen4-device-smoke").write_bytes(b"synthetic smoke")
    (bin_dir / "korgis-qwen4-candidate-fit").write_bytes(b"synthetic fit")
    return binary


def _record(tmp_path, patched=_PATCHED):
    return _MODULE.record(tmp_path, "metal", _UPSTREAM, patched,
                          "b" * 40, "c" * 40, "d" * 40)


def test_candidate_receipt_distinguishes_patched_source(tmp_path):
    binary = _fixture(tmp_path)
    receipt = _record(tmp_path)
    assert receipt["patched_source_commit"] == _PATCHED
    assert receipt["official_release"] is False
    assert receipt["model_inference_exercised"] is False
    assert receipt["device_memory_safety_claim"] is False
    assert receipt["binary_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    assert receipt["device_smoke_sha256"] == hashlib.sha256(b"synthetic smoke").hexdigest()
    assert receipt["candidate_fit_sha256"] == hashlib.sha256(b"synthetic fit").hexdigest()
    assert str(tmp_path) not in str(receipt)


@pytest.mark.parametrize("commit,flags", [(_UPSTREAM, True), (_PATCHED, False)])
def test_candidate_receipt_fails_closed(tmp_path, commit, flags):
    _fixture(tmp_path, commit, flags)
    with pytest.raises(ValueError):
        _record(tmp_path)


def test_candidate_receipt_refuses_official_revision(tmp_path):
    with pytest.raises(ValueError):
        _record(tmp_path, _UPSTREAM)


def test_candidate_receipt_requires_retained_smoke(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "bin" / "korgis-qwen4-device-smoke").unlink()
    with pytest.raises(ValueError, match="candidate executable missing"):
        _record(tmp_path)
