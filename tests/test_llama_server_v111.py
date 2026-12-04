from __future__ import annotations

import pytest

from local_llm_server.llama_server_compat import (
    build_llama_server_command, validate_llama_server_binary,
)
from local_llm_server.runtime_identity import resolved_config_digest


def _compat(commit="1579b0254527", build=1):
    return validate_llama_server_binary(
        "/tmp/server", run_command=lambda _: f"version: 1.1.1 (build {build}, commit `{commit}`)",
    )


def _cmd(cfg=None, *, compatibility=None, help_text="--lazy-mode MODE"):
    return build_llama_server_command(
        binary="/tmp/server", model_path="/tmp/model.gguf", mmproj_path=None,
        host="127.0.0.1", port=8091, cfg=cfg or {},
        compatibility=compatibility or _compat(),
        v1_help_runner=lambda _: help_text,
    )


def test_shallow_exact_release_and_explicit_default():
    compat = _compat()
    assert compat.profile == "attributed-v1.1.1"
    assert compat.modern_runtime_options
    cmd = _cmd()
    assert cmd[cmd.index("--lazy-mode") + 1] == "off"


@pytest.mark.parametrize("mode", ["on", "auto", "off"])
def test_mode_and_config_identity(mode):
    cfg = {"llama_server_lazy_mode": mode, "llama_server_load_mode": "mmap"}
    cmd = _cmd(cfg)
    assert cmd[cmd.index("--lazy-mode") + 1] == mode
    assert resolved_config_digest(cfg) != resolved_config_digest({"llama_server_load_mode": "mmap"})


@pytest.mark.parametrize("cfg", [
    {"llama_server_lazy_mode": "invalid"},
    {"llama_server_lazy_mode": "on"},
    {"llama_server_lazy_mode": "on", "llama_server_load_mode": "mlock"},
    {"llama_server_lazy_mode": "on", "llama_server_load_mode": "mmap",
     "llama_server_moe_stream_cache_gib": 1},
])
def test_invalid_or_combined_modes_refused(cfg):
    with pytest.raises(ValueError):
        _cmd(cfg)


def test_refuse_old_and_unadvertised():
    with pytest.raises(ValueError, match="v1.1.1"):
        _cmd({"llama_server_lazy_mode": "on"}, compatibility=_compat("2d8a325", 1))
    with pytest.raises(RuntimeError, match="does not advertise"):
        _cmd(help_text="--lazy-mode-other")


def test_native_environment_cannot_override(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_LAZY_MODE", "on")
    with pytest.raises(ValueError, match="LLAMA_ARG_LAZY_MODE"):
        _cmd()


def test_cpu_expert_placement_is_opt_in_and_identity_bound():
    cfg = {"llama_server_lazy_mode": "on", "llama_server_load_mode": "mmap",
           "llama_server_expert_placement": "cpu"}
    cmd = _cmd(cfg, help_text="--lazy-mode MODE\n--cpu-moe")
    assert "--cpu-moe" in cmd
    assert "--cpu-moe" not in _cmd()
    assert resolved_config_digest(cfg) != resolved_config_digest(
        {**cfg, "llama_server_expert_placement": "auto"}
    )
    with pytest.raises(RuntimeError, match="--cpu-moe"):
        _cmd(cfg)
    with pytest.raises(ValueError, match="v1.1.1"):
        _cmd(cfg, compatibility=_compat("2d8a325", 1))
    with pytest.raises(ValueError, match="requires lazy"):
        _cmd({"llama_server_expert_placement": "cpu", "llama_server_load_mode": "mmap"})


@pytest.mark.parametrize("env", ["LLAMA_ARG_CPU_MOE", "LLAMA_ARG_N_CPU_MOE", "LLAMA_ARG_OVERRIDE_TENSOR"])
def test_native_expert_placement_env_cannot_change_identity(monkeypatch, env):
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        _cmd()
