"""Offline native HTTP diagnostics contract."""
import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

path = Path(__file__).resolve().parents[1] / "src/local_llm_server/llama_http_diagnostics.py"
spec = importlib.util.spec_from_file_location("llama_http_diagnostics", path)
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


class LlamaHttpDiagnosticsTests(unittest.TestCase):
    def simulate(self, enabled, body):
        buffer = io.BytesIO(body)
        error = HTTPError("http://127.0.0.1:8092/v1/chat/completions",
                          500, "Internal Server Error", None, buffer)
        console = io.StringIO()
        with patch.dict(os.environ, {diagnostics.DEBUG_ENV: enabled}), \
                patch.object(diagnostics.urllib.request, "urlopen", side_effect=error), \
                contextlib.redirect_stderr(console), self.assertRaises(HTTPError) as raised:
            with diagnostics.open_llama_response(Request(error.url), timeout=1):
                self.fail("HTTP failure yielded a response")
        self.assertIs(raised.exception, error)
        return console.getvalue(), buffer.tell()

    def test_default_does_not_read_or_print_native_body(self):
        console, consumed = self.simulate("", b"private prompt")
        self.assertEqual(console, "")
        self.assertEqual(consumed, 0)

    def test_opt_in_preserves_original_status_and_native_body(self):
        console, _ = self.simulate("1", b'{"error":{"message":"native failure"}}')
        data = json.loads(console.removeprefix("LLAMA_NATIVE_HTTP_ERROR "))
        self.assertEqual(data["status"], 500)
        self.assertEqual(json.loads(data["body"])["error"]["message"], "native failure")
        self.assertFalse(data["truncated"])

    def test_body_is_bounded_and_control_chars_escaped(self):
        console, consumed = self.simulate("1", b"\x1b\n" + b"x" * 10000)
        data = json.loads(console.removeprefix("LLAMA_NATIVE_HTTP_ERROR "))
        self.assertTrue(data["truncated"])
        self.assertEqual(consumed, diagnostics.MAX_BODY_BYTES + 1)
        self.assertEqual(len(data["body"]), diagnostics.MAX_BODY_BYTES)
        self.assertEqual(console.count("\n"), 1)
        self.assertNotIn("\x1b", console)

    def test_successful_response_is_forwarded_unchanged(self):
        response = io.BytesIO(b"ok")
        with patch.object(diagnostics.urllib.request, "urlopen", return_value=response):
            with diagnostics.open_llama_response(Request("http://127.0.0.1"), timeout=1) as actual:
                self.assertIs(actual, response)
                self.assertEqual(actual.read(), b"ok")
        self.assertTrue(response.closed)

if __name__ == "__main__":
    unittest.main()
