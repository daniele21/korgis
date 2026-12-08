from types import SimpleNamespace
from unittest.mock import Mock

from local_llm_server import qwen4_receipt_refresh as refresh


def test_refresh_only_expected_bundle(monkeypatch, tmp_path):
    old = SimpleNamespace(sha256=refresh._EXPECTED, artifact_path=str(tmp_path / "weights"))
    fresh = Mock(sha256=refresh._EXPECTED, shards=[
        SimpleNamespace(size_bytes=n) for n in refresh._SIZES])
    fresh.matches_file.return_value = True
    store = Mock()
    store.load.return_value = old
    store.valid_for_file.return_value = fresh
    diagnostic = {"receipt_manifest_sha256": refresh._EXPECTED,
                  "registry_matches_receipt": True, "registry_shard_sizes_bytes": refresh._SIZES,
                  "receipt_shard_count": 2, "reason": "receipt_stamp_stale"}
    monkeypatch.setattr(refresh, "inspect_local_bundle", lambda *a: (diagnostic, None))
    create = Mock(return_value=fresh)
    monkeypatch.setattr(refresh.ArtifactVerificationReceipt, "for_gguf_bundle", create)
    result = refresh.refresh(store)
    assert result["status"] == "verified"
    store.save.assert_called_once_with(fresh)
    store.reset_mock()
    fresh.sha256 = "a" * 64
    result = refresh.refresh(store)
    assert result["reason"] == "local_content_identity_mismatch"
    store.save.assert_not_called()
    diagnostic["registry_matches_receipt"] = False
    create.reset_mock()
    assert refresh.refresh(store)["reason"] == "unexpected_local_bundle"
    create.assert_not_called()
