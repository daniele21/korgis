"""Explicit local-only refresh of the exact experimental Qwen4 receipt."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from .artifact_identity import ArtifactVerificationReceipt
from .artifact_verification import ArtifactVerificationStore
from .qwen4_candidate_preflight import _MODEL_ID
from .qwen4_component_sample import inspect_local_bundle

_EXPECTED = "ec0f689348a300bad004fb50feccb67914a5ca1263111c33d544a2f2d82e250c"
_SIZES = [23664328800, 11520258240]


def refresh(store: ArtifactVerificationStore) -> dict:
    report = {"schema": "korgis-qwen4-receipt-refresh-v1", "status": "blocked",
              "reason": "not_checked", "manifest_sha256": None, "receipt_updated": False,
              "model_downloaded": False, "load_authorized": False}
    try:
        diagnostic, valid = inspect_local_bundle(store, _EXPECTED)
        report["before"] = diagnostic
        if (diagnostic["receipt_manifest_sha256"] != _EXPECTED
                or diagnostic["registry_matches_receipt"] is not True
                or diagnostic["registry_shard_sizes_bytes"] != _SIZES
                or diagnostic["receipt_shard_count"] != 2):
            raise ValueError("unexpected_local_bundle")
        if valid is not None:
            report.update(status="verified", reason="already_valid", manifest_sha256=_EXPECTED)
            return report
        if diagnostic["reason"] != "receipt_stamp_stale":
            raise ValueError("not_stale_receipt")
        old = store.load(_MODEL_ID)
        if old is None or old.sha256 != _EXPECTED:
            raise ValueError("receipt_changed_before_verification")
        fresh = ArtifactVerificationReceipt.for_gguf_bundle(_MODEL_ID, Path(old.artifact_path))
        report["manifest_sha256"] = fresh.sha256
        if fresh.sha256 != _EXPECTED or [s.size_bytes for s in fresh.shards] != _SIZES:
            raise ValueError("local_content_identity_mismatch")
        if store.load(_MODEL_ID) != old or not fresh.matches_file():
            raise ValueError("bundle_or_receipt_changed")
        store.save(fresh)
        report["receipt_updated"] = True
        if store.valid_for_file(_MODEL_ID, fresh.artifact_path) != fresh:
            raise ValueError("refreshed_receipt_not_valid")
        report.update(status="verified", reason="receipt_refreshed")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # Never disclose filesystem paths or arbitrary exception messages.
        known = {"unexpected_local_bundle", "not_stale_receipt",
                 "receipt_changed_before_verification", "local_content_identity_mismatch",
                 "bundle_or_receipt_changed", "refreshed_receipt_not_valid"}
        report["reason"] = str(exc) if str(exc) in known else "local_verification_failed"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-local-rehash", action="store_true", required=True)
    parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return 2
    report = refresh(ArtifactVerificationStore())
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
