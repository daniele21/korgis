from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from local_llm_server.config import build_config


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



def test_llama_server_moe_streaming_environment_is_typed(monkeypatch, tmp_path):
    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_STREAM_CACHE_GIB", "4")
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_STREAM_IO_THREADS", "2")

    cfg = build_config(model="demo")

    assert cfg["llama_server_moe_stream_cache_gib"] == 4
    assert cfg["llama_server_moe_stream_io_threads"] == 2


def test_llama_server_moe_streaming_rejects_non_llama_backend(monkeypatch, tmp_path):
    import pytest

    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_BACKEND", "llama_cpp")
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_STREAM_CACHE_GIB", "4")

    with pytest.raises(ValueError, match="requires the llama_server backend"):
        build_config(model="demo")


def test_llama_server_moe_io_threads_require_cache(monkeypatch, tmp_path):
    import pytest

    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_STREAM_IO_THREADS", "4")

    with pytest.raises(ValueError, match="require a cache budget"):
        build_config(model="demo")


def test_llama_server_v1_moe_cache_environment_is_typed(monkeypatch, tmp_path):
    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_CACHE_MIB", "512")
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_CACHE_CPU_SHARE", "0.25")

    cfg = build_config(model="demo")
    assert cfg["llama_server_moe_cache_mib"] == 512
    assert cfg["llama_server_moe_cache_cpu_share"] == 0.25


def test_llama_server_v1_moe_cache_rejects_wrong_backend(monkeypatch, tmp_path):
    import pytest

    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_BACKEND", "mlx")
    monkeypatch.setenv("LOCAL_LLM_SERVER_MOE_CACHE_MIB", "128")

    with pytest.raises(ValueError, match="requires the llama_server backend"):
        build_config(model="demo")


def test_llama_server_v1_fp8_rejects_non_llama_backend(monkeypatch, tmp_path):
    import pytest

    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_BACKEND", "mlx")
    monkeypatch.setenv("LOCAL_LLM_SERVER_CACHE_TYPE_K", "f8_e4m3")

    with pytest.raises(ValueError, match="FP8 KV cache requires the llama_server backend"):
        build_config(model="demo")


def test_v111_lazy_mode_config_is_explicit(monkeypatch, tmp_path):
    _patch_registry(monkeypatch, tmp_path)
    assert build_config(model="demo")["llama_server_lazy_mode"] is None
    monkeypatch.setenv("LOCAL_LLM_SERVER_LAZY_MODE", "on")
    monkeypatch.setenv("LOCAL_LLM_SERVER_LOAD_MODE", "mmap")
    assert build_config(model="demo")["llama_server_lazy_mode"] == "on"
    monkeypatch.setenv("LOCAL_LLM_BACKEND", "llama_cpp")
    with pytest.raises(ValueError, match="requires the llama_server backend"):
        build_config(model="demo")


def test_v111_invalid_lazy_mode_fails_closed(monkeypatch, tmp_path):
    _patch_registry(monkeypatch, tmp_path)
    monkeypatch.setenv("LOCAL_LLM_SERVER_LAZY_MODE", "invalid")
    with pytest.raises(ValueError, match="llama_server_lazy_mode"):
        build_config(model="demo")
