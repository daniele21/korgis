"""Deterministic specialist-runtime isolation tests; no downloads or native builds."""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from local_llm_server import runtime_provisioning as provision
from local_llm_server.llama_server_compat import resolve_llama_server_binary
from local_llm_server.runtime_identity import resolved_config_digest


class RuntimeProvisioningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        for obj, value in (("system", "Darwin"), ("machine", "arm64")):
            mock = patch.object(provision.platform, obj, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def fake_build(self, stage, _payload):
        candidate = stage / "llama-server"
        candidate.write_bytes(b"test-binary")
        candidate.chmod(0o700)

    def prepared(self):
        with patch.object(provision, "_patch_bytes", return_value=b"fixture"), patch.object(
            provision, "_build", side_effect=self.fake_build
        ):
            return provision.prepare_runtime("loyal-6gb", provision.LOYAL_RECIPE, home=self.home)

    def test_missing_receipt_fails_closed_even_with_global_binary(self):
        with patch.dict(os.environ, {"LOCAL_LLM_SERVER_BIN": "/unrelated/llama-server"}):
            with self.assertRaisesRegex(RuntimeError, "runtime prepare loyal-6gb"):
                resolve_llama_server_binary({
                    "model": "loyal-6gb", "runtime_recipe": provision.LOYAL_RECIPE,
                    "llama_server_allow_unvalidated": True,
                }, home=self.home)
        self.assertFalse((self.home / ".local-llm").exists())

    def test_prepare_is_idempotent_and_shared_by_thinking_profile(self):
        first = self.prepared()
        with patch.object(provision, "_patch_bytes", side_effect=AssertionError("network")):
            second = provision.prepare_runtime("loyal-6gb-thinking", provision.LOYAL_RECIPE, home=self.home)
        self.assertEqual(first, second)
        self.assertEqual(first.parent, provision._runtime_dir(self.home))
        self.assertTrue((first.parent / "receipt.json").is_file())

    def test_managed_binary_wins_even_with_global_path(self):
        binary = self.prepared()
        with patch.dict(os.environ, {"LOCAL_LLM_SERVER_BIN": "/unrelated/llama-server"}):
            path, compatibility = resolve_llama_server_binary({
                "model": "loyal-6gb", "runtime_recipe": provision.LOYAL_RECIPE,
            }, home=self.home, run_command=lambda _: "version: 20000 (8f504eec6)")
        self.assertEqual(path, binary)
        self.assertTrue(compatibility.supported)

    def test_unmanaged_model_binary_selection_is_unchanged(self):
        standard = self.home / "standard-llama-server"
        standard.write_text("fixture")
        standard.chmod(0o700)
        with patch.object(provision, "resolve_runtime_binary", side_effect=AssertionError("managed lookup")):
            path, _ = resolve_llama_server_binary(
                {"model": "qwen", "llama_server_bin": str(standard)},
                home=self.home, run_command=lambda _: "version: 20000 (12345678)")
        self.assertEqual(path, standard)

    def test_corrupted_binary_fails_closed_and_is_not_rebuilt(self):
        binary = self.prepared()
        binary.write_bytes(b"changed")
        with patch.object(provision, "_build", side_effect=AssertionError("must not overwrite")):
            with self.assertRaises(RuntimeError):
                provision.prepare_runtime("loyal-6gb", provision.LOYAL_RECIPE, home=self.home)
        self.assertEqual(binary.read_bytes(), b"changed")

    def test_failed_build_does_not_publish(self):
        with patch.object(provision, "_patch_bytes", return_value=b"fixture"), patch.object(
            provision, "_build", side_effect=subprocess.CalledProcessError(1, ["git", "apply"])
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                provision.prepare_runtime("loyal-6gb", provision.LOYAL_RECIPE, home=self.home)
        self.assertFalse(provision._runtime_dir(self.home).exists())
        self.assertEqual(list(provision._runtime_dir(self.home).parent.glob("*-stage-*")), [])

    def test_untrusted_patch_rejected_without_network(self):
        path = self.home / ".lmstudio/models/LoyalAI/loyal-6gb/runtime/llama-cpp-explicit-post.patch"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"tampered")
        with patch.object(provision.urllib.request, "urlopen", side_effect=AssertionError("network")):
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                provision._patch_bytes(self.home)

    def test_recipe_explicitly_excludes_only_disabled_cuda_path(self):
        self.assertEqual(provision.PATCH_EXCLUDES, ("ggml/src/ggml-cuda/*",))
        self.assertIn("-DGGML_CUDA=OFF", provision.CMAKE_FLAGS)
        self.assertIn("-DGGML_METAL=ON", provision.CMAKE_FLAGS)
        self.assertEqual(provision._spec()["patch_excludes"], list(provision.PATCH_EXCLUDES))

    def test_recipe_cannot_be_applied_to_another_model(self):
        with self.assertRaises(ValueError):
            provision.prepare_runtime("qwen", provision.LOYAL_RECIPE, home=self.home)
        with self.assertRaises(ValueError):
            provision.prepare_runtime("loyal-6gb", "untrusted-url", home=self.home)

    def test_recipe_and_binary_digest_distinguish_runtime_fingerprints(self):
        regular = {"backend": "llama_server"}
        managed = {**regular, "runtime_recipe": provision.LOYAL_RECIPE,
                   "runtime_binary_sha256": hashlib.sha256(b"a").hexdigest()}
        rebuilt = {**managed, "runtime_binary_sha256": hashlib.sha256(b"b").hexdigest()}
        self.assertNotEqual(resolved_config_digest(regular), resolved_config_digest(managed))
        self.assertNotEqual(resolved_config_digest(managed), resolved_config_digest(rebuilt))


if __name__ == "__main__":
    unittest.main()
