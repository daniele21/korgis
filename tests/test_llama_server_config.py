from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from local_llm_server.config import build_config
from local_llm_server.core.contracts import GenerationOptions, InferenceError
from local_llm_server.reasoning_controls import reasoning_backend_kwargs


def _patch_registry(monkeypatch, tmp_path: Path, *, params: dict | None = None) -> None:
    monkeypatch.setattr(
        "local_llm_server.config.load_registry",
        lambda: {
            "models_dir": tmp_path / "models",
            "default_model": "demo",
            "defaults": {},
            "models": {
                "demo": {
                    "model_id": "org/demo",
                    "backend": "llama_server",
                    "params": dict(params or {}),
                }
            },
        },
    )
    monkeypatch.setattr(
        "local_llm_server.config.resolve_registry_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            model_path=str(tmp_path / "model.gguf"),
            source_type="managed",
            downloaded=True,
            mmproj_path=None,
        ),
    )


def test_llama_server_modern_profile_defaults_are_explicit(monkeypatch, tmp_path):
    _patch_registry(monkeypatch, tmp_path)

    cfg = build_config(model="demo")

    assert cfg["llama_server_allow_unvalidated"] is False
    assert cfg["llama_server_cont_batching"] is True
    assert cfg["llama_server_kv_unified"] is True
    assert cfg["llama_server_gpu_layers"] == "auto"
    assert cfg["llama_server_load_mode"] == "auto"
    assert cfg["llama_server_fit"] is True
    assert cfg["llama_server_fit_target_mib"] is None
    assert cfg["llama_server_fit_ctx"] is None
    assert cfg["llama_server_cache_type_k"] is None
    assert cfg["llama_server_cache_type_v"] is None
    assert cfg["llama_server_cache_ram_mib"] is None


def test_llama_server_environment_controls_are_typed(monkeypatch, tmp_path):
    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_SERVER_ALLOW_UNVALIDATED", "true")
    monkeypatch.setenv("LOCAL_LLM_SERVER_CONT_BATCHING", "false")
    monkeypatch.setenv("LOCAL_LLM_SERVER_KV_UNIFIED", "false")
    monkeypatch.setenv("LOCAL_LLM_SERVER_GPU_LAYERS", "all")
    monkeypatch.setenv("LOCAL_LLM_SERVER_LOAD_MODE", "mmap")
    monkeypatch.setenv("LOCAL_LLM_SERVER_FIT", "false")
    monkeypatch.setenv("LOCAL_LLM_SERVER_FIT_TARGET_MIB", "2048")
    monkeypatch.setenv("LOCAL_LLM_SERVER_FIT_CTX", "8192")
    monkeypatch.setenv("LOCAL_LLM_SERVER_CACHE_TYPE_K", "q8_0")
    monkeypatch.setenv("LOCAL_LLM_SERVER_CACHE_TYPE_V", "q4_0")
    monkeypatch.setenv("LOCAL_LLM_SERVER_CACHE_RAM_MIB", "4096")

    cfg = build_config(model="demo")

    assert cfg["llama_server_allow_unvalidated"] is True
    assert cfg["llama_server_cont_batching"] is False
    assert cfg["llama_server_kv_unified"] is False
    assert cfg["llama_server_gpu_layers"] == "all"
    assert cfg["llama_server_load_mode"] == "mmap"
    assert cfg["llama_server_fit"] is False
    assert cfg["llama_server_fit_target_mib"] == 2048
    assert cfg["llama_server_fit_ctx"] == 8192
    assert cfg["llama_server_cache_type_k"] == "q8_0"
    assert cfg["llama_server_cache_type_v"] == "q4_0"
    assert cfg["llama_server_cache_ram_mib"] == 4096


def test_model_specific_llama_server_binary_env_is_authoritative(monkeypatch, tmp_path):
    _patch_registry(
        monkeypatch,
        tmp_path,
        params={"llama_server_bin_env": "PRISM_LLAMA_SERVER_BIN"},
    )
    monkeypatch.setenv("PRISM_LLAMA_SERVER_BIN", "/opt/prism/llama-server")
    monkeypatch.setenv("LOCAL_LLM_SERVER_BIN", "/opt/stock/llama-server")

    cfg = build_config(model="demo")

    assert cfg["llama_server_bin"] == "/opt/prism/llama-server"


def test_explicit_llama_server_binary_overrides_model_specific_env(monkeypatch, tmp_path):
    _patch_registry(
        monkeypatch,
        tmp_path,
        params={"llama_server_bin_env": "PRISM_LLAMA_SERVER_BIN"},
    )
    monkeypatch.setenv("PRISM_LLAMA_SERVER_BIN", "/opt/prism/llama-server")

    cfg = build_config(model="demo", llama_server_bin="/tmp/explicit-llama-server")

    assert cfg["llama_server_bin"] == "/tmp/explicit-llama-server"


def test_model_specific_llama_server_binary_env_fails_closed_when_missing(
    monkeypatch,
    tmp_path,
):
    _patch_registry(
        monkeypatch,
        tmp_path,
        params={"llama_server_bin_env": "PRISM_LLAMA_SERVER_BIN"},
    )
    monkeypatch.delenv("PRISM_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.setenv("LOCAL_LLM_SERVER_BIN", "/opt/stock/llama-server")

    with pytest.raises(ValueError, match="PRISM_LLAMA_SERVER_BIN"):
        build_config(model="demo")


def test_model_specific_llama_server_binary_param_resolves_when_env_unset(
    monkeypatch,
    tmp_path,
):
    _patch_registry(
        monkeypatch,
        tmp_path,
        params={
            "llama_server_bin_env": "CUSTOM_LLAMA_SERVER_BIN",
            "llama_server_bin": "/opt/custom/llama-server",
        },
    )
    monkeypatch.delenv("CUSTOM_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.setenv("LOCAL_LLM_SERVER_BIN", "/opt/stock/llama-server")

    cfg = build_config(model="demo")

    assert cfg["llama_server_bin"] == "/opt/custom/llama-server"


def test_model_specific_llama_server_min_build_flows_into_resolved_config(
    monkeypatch,
    tmp_path,
):
    _patch_registry(
        monkeypatch,
        tmp_path,
        params={"llama_server_min_build": 10828},
    )

    cfg = build_config(model="demo")

    assert cfg["llama_server_min_build"] == 10828


@pytest.mark.parametrize("budget", [64, 128, 256, 512])
def test_loyal_managed_thinking_profile_routes_qualified_budget(monkeypatch, tmp_path, budget):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        "local_llm_server.config.resolve_registry_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            model_path=str(tmp_path / "loyal-6gb.gguf"),
            source_type="managed",
            downloaded=True,
            mmproj_path=None,
        ),
    )
    thinking = build_config(model="loyal-6gb-thinking")
    off = build_config(model="loyal-6gb")
    assert thinking["artifact_sha256"] == off["artifact_sha256"]
    assert thinking["runtime_recipe"] == off["runtime_recipe"] == "loyal-metal-v1"
    assert thinking["llama_server_bin"] is None
    assert thinking["enable_thinking"] is True
    assert thinking["reasoning_controls"]["budget_supported"] is True
    assert off["enable_thinking"] is False
    assert not off["reasoning_controls"].get("budget_supported", False)
    generation = GenerationOptions(max_tokens=2048, reasoning_budget=budget, enable_thinking=True)
    assert reasoning_backend_kwargs(generation, thinking) == {"reasoning_budget_tokens": budget}
    with pytest.raises(InferenceError):
        reasoning_backend_kwargs(generation, off)
    with pytest.raises(InferenceError):
        reasoning_backend_kwargs(
            GenerationOptions(max_tokens=2048, reasoning_budget=budget, enable_thinking=False), thinking
        )
    with pytest.raises(InferenceError):
        reasoning_backend_kwargs(GenerationOptions(max_tokens=budget, reasoning_budget=budget), thinking)
