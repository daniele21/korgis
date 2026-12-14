from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_script = Path(__file__).resolve().parents[1] / "scripts" / "gb10_model_manifest.py"
_spec = importlib.util.spec_from_file_location("gb10_model_manifest", _script)
manifest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(manifest)


def _file(name, content):
    return SimpleNamespace(rfilename=name, size=len(content),
                           lfs=SimpleNamespace(sha256=hashlib.sha256(content).hexdigest()))


def test_numbered_gguf_requires_complete_single_bundle():
    prefix = "model"
    assert manifest._gguf_files(["model-00002-of-00002.gguf", "model-00001-of-00002.gguf"], prefix) == [
        "model-00001-of-00002.gguf", "model-00002-of-00002.gguf"]
    for names in (["model-00002-of-00002.gguf"],
                  ["model.gguf", "model-00001-of-00001.gguf"],
                  ["model-00001-of-00002.gguf", "model-00002-of-00003.gguf"]):
        with pytest.raises(ValueError):
            manifest._gguf_files(names, prefix)


def test_manifest_and_local_verification(tmp_path):
    key = "gpt-oss-120b-gguf"
    name = "gpt-oss-120b-MXFP4.gguf"
    content = b"synthetic test weights"
    info = SimpleNamespace(sha="a" * 40, siblings=[_file(name, content), _file("README.md", b"readme")])
    result = manifest.make_manifest(key, info)
    assert result["weight_bytes"] == len(content)
    assert result["local_bytes_verified"] is False
    assert result["load_authorized"] is False
    (tmp_path / name).write_bytes(content)
    verified = manifest.verify_local(result, tmp_path)
    assert verified["local_bytes_verified"] is True
    assert verified["runtime_qualified"] is False
    (tmp_path / name).write_bytes(b"x" * len(content))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manifest.verify_local(result, tmp_path)


def test_missing_metadata_and_mutable_revision_refused():
    key = "gpt-oss-120b-gguf"
    weight = _file("gpt-oss-120b-MXFP4.gguf", b"abc")
    with pytest.raises(ValueError, match="immutable"):
        manifest.make_manifest(key, SimpleNamespace(sha="main", siblings=[weight]))
    weight.lfs = None
    with pytest.raises(ValueError, match="SHA-256"):
        manifest.make_manifest(key, SimpleNamespace(sha="a" * 40, siblings=[weight]))
