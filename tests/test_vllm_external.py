from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from local_llm_server.vllm_external import VLLMExternalEngine, validate_endpoint


@pytest.fixture
def endpoint():
    state = {"model": "test/model", "requests": [], "mode": "normal"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, value):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
            elif self.path == "/v1/models":
                self.send_json({"data": [{"id": state["model"]}]})
            elif self.path == "/version":
                self.send_json({"version": "0.18.0"})
            else:
                self.send_error(404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(payload)
            if state["mode"] == "error":
                self.send_error(400, "private body")
                return
            model = "wrong" if state["mode"] == "wrong-model" else state["model"]
            if not payload["stream"]:
                self.send_json({"model": model, "choices": [{"message": {
                    "content": "OK", "reasoning": "trace",
                }}], "usage": {"completion_tokens": 1}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in (
                {"model": model, "choices": [{"delta": {"content": "O"}}]},
                {"model": model, "choices": [{"delta": {"content": "K"}}]},
                {"model": model, "choices": [], "usage": {"completion_tokens": 2}},
            ):
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            if state["mode"] != "truncated":
                self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield {"vllm_base_url": f"http://127.0.0.1:{server.server_port}/v1",
               "model_id": "test/model", "timeout": 3}, state
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


@pytest.mark.parametrize("url", [
    "https://127.0.0.1:8000/v1", "http://localhost:8000/v1",
    "http://127.0.0.1:1235/v1", "http://127.0.0.1:8000/v1?x=y",
    "http://10.0.0.1:8000/v1", "http://127.0.0.1:99999/v1",
    "http://user:pass@127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1/",
])
def test_reject_unsafe_endpoint(url):
    with pytest.raises(ValueError):
        validate_endpoint(url, public_port=1235)


def test_model_check_and_translation(endpoint):
    cfg, state = endpoint
    engine = VLLMExternalEngine(cfg)
    assert engine.backend_version == "0.18.0"
    result = engine.complete({"model": "alias", "messages": [], "repeat_penalty": 1.1,
                              "enable_thinking": True, "top_k": 0,
                              "response_format": {"type": "json_object"}})
    sent = state["requests"][0]
    assert sent["model"] == "test/model"
    assert sent["repetition_penalty"] == 1.1
    assert sent["top_k"] == -1
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent["response_format"] == {"type": "json_object"}
    assert result["choices"][0]["message"]["reasoning_content"] == "trace"
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.complete({})
    # Detach did not terminate the endpoint.
    assert VLLMExternalEngine(cfg).backend_version == "0.18.0"


def test_sse_is_incremental_and_preserves_usage(endpoint):
    cfg, state = endpoint
    engine = VLLMExternalEngine(cfg)
    stream = engine.stream({"messages": []})
    assert next(stream)["choices"][0]["delta"]["content"] == "O"
    rest = list(stream)
    assert rest[-1]["usage"] == {"completion_tokens": 2}
    assert state["requests"][0]["stream_options"] == {"include_usage": True}
    state["mode"] = "truncated"
    with pytest.raises(RuntimeError, match="terminal marker"):
        list(engine.stream({"messages": []}))


def test_model_mismatch_and_errors_fail_closed(endpoint):
    cfg, state = endpoint
    engine = VLLMExternalEngine(cfg)
    state["mode"] = "wrong-model"
    with pytest.raises(RuntimeError, match="response model"):
        engine.complete({})
    state["mode"] = "error"
    with pytest.raises(RuntimeError, match="HTTP 400") as error:
        engine.complete({})
    assert "private body" not in str(error.value)
    state["model"] = "changed"
    with pytest.raises(RuntimeError, match="not advertised"):
        engine.complete({})


def test_exclusive_attachment_and_partial_identity(endpoint, monkeypatch):
    from local_llm_server import config, engine as engines
    from local_llm_server.identity_api import _runtime_identity_payload
    from local_llm_server.product_runtime_manager import ProductRuntimeManager
    from local_llm_server.resource_manager import ResourceManager
    from local_llm_server.resources import ResourceBudget

    cfg, _ = endpoint
    external = {**cfg, "model": "external", "backend": "vllm_external",
                "artifact_sha256": "a" * 64, "artifact_revision": "claimed"}
    local = {"model": "local", "model_id": "local", "backend": "llama_cpp"}
    monkeypatch.setattr(config, "build_config", lambda model, **_: dict(external if model == "external" else local))
    monkeypatch.setattr(engines, "load_llm", lambda cfg: VLLMExternalEngine(cfg))
    manager = ProductRuntimeManager()
    runtime, created = manager.load("external")
    assert created and runtime.resource_reservation_id is None
    assert runtime.cfg["resource_admission"]["decision"] == "unknown"
    identity = _runtime_identity_payload(runtime)
    assert identity["model"]["artifact_digest"] is None
    assert identity["runtime"]["evidence_grade"] == "partial"
    assert identity["hardware"]["system"] == "unknown"
    assert cfg["vllm_base_url"] not in str(identity)
    assert not manager.residency_policy_snapshot()["runtimes"][0]["evictable"]
    with pytest.raises(ValueError, match="External-only"):
        manager.load("local")
    with pytest.raises(ValueError, match="cannot be reloaded"):
        manager.reload("external")
    manager.unload("external")
    with pytest.raises(ValueError, match="External-only"):
        manager.load("local")
    limited = ProductRuntimeManager(resource_manager=ResourceManager(ResourceBudget(1024)))
    with pytest.raises(ValueError, match="Managed memory budget"):
        limited.load("external")


def test_registry_external_config_never_downloads(tmp_path, monkeypatch):
    from local_llm_server.config import build_config
    from local_llm_server import download_model

    registry = tmp_path / "external.yaml"
    registry.write_text("""
models:
  test-vllm:
    backend: vllm_external
    model_id: test/model
    tasks: [chat, structured_generation]
    input_modalities: [text]
    output_modalities: [text]
    features: [streaming, structured_output]
    params:
      vllm_base_url: http://127.0.0.1:8000/v1
""")
    monkeypatch.setenv("LOCAL_LLM_REGISTRY_PATHS", str(registry))
    cfg = build_config(model="test-vllm")
    assert cfg["backend"] == "vllm_external"
    assert cfg["no_download"] is True
    assert cfg["model_downloaded"] is False
    with pytest.raises(ValueError, match="owns model downloads"):
        download_model("test-vllm")
    with pytest.raises(ValueError, match="loopback"):
        build_config(model="test-vllm", host="0.0.0.0")
