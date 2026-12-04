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


_CACHE_CFG = {
    "llama_server_lazy_mode": "on", "llama_server_load_mode": "mmap",
    "llama_server_expert_placement": "cpu", "llama_server_repack_mode": "off",
    "llama_server_moe_cache_mib": 1024, "llama_server_moe_cache_cpu_share": 0.0,
}
_CACHE_HELP = "--lazy-mode MODE\n--cpu-moe\n--no-repack\n--moe-cache-mib N\n--moe-cache-cpu-share F"


def test_v111_no_repack_is_explicit_and_identity_bound():
    cfg = {"llama_server_repack_mode": "off"}
    assert "--no-repack" in _cmd(cfg, help_text="--lazy-mode MODE\n--no-repack")
    assert "--no-repack" not in _cmd()
    assert resolved_config_digest(cfg) != resolved_config_digest({"llama_server_repack_mode": "on"})
    with pytest.raises(RuntimeError, match="--no-repack"):
        _cmd(cfg, help_text="--lazy-mode MODE\n--no-repack-other")
    with pytest.raises(ValueError, match="v1.1.1"):
        _cmd(cfg, compatibility=_compat("2d8a325", 1))


@pytest.mark.parametrize("size", [1024, 2048])
def test_v111_cpu_mmap_lazy_cache_is_additive(size, tmp_path):
    from local_llm_server.memory_envelope import resident_memory_envelope

    cfg = {**_CACHE_CFG, "llama_server_moe_cache_mib": size}
    cmd = _cmd(cfg, help_text=_CACHE_HELP)
    assert "--cpu-moe" in cmd and "--no-repack" in cmd
    assert cmd[cmd.index("--moe-cache-mib") + 1] == str(size)
    assert cmd[cmd.index("--moe-cache-cpu-share") + 1] == "0.0"
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    full = {**cfg, "model_path": str(model), "resource_model_weights_bytes": 4 * 1024**3}
    without = {**full, "llama_server_moe_cache_mib": None, "llama_server_moe_cache_cpu_share": None}
    assert resident_memory_envelope(full).accounted_bytes == (
        resident_memory_envelope(without).accounted_bytes + size * 1024**2
    )


@pytest.mark.parametrize("key,value", [
    ("llama_server_repack_mode", None), ("llama_server_repack_mode", "on"),
    ("llama_server_expert_placement", "auto"), ("llama_server_lazy_mode", "off"),
    ("llama_server_load_mode", "none"), ("llama_server_moe_cache_mib", 4096),
    ("llama_server_moe_cache_mib", True), ("llama_server_moe_stream_cache_gib", 1),
])
def test_v111_rejects_unqualified_cache_combinations(key, value):
    with pytest.raises(ValueError):
        _cmd({**_CACHE_CFG, key: value}, help_text=_CACHE_HELP)


@pytest.mark.parametrize("env", [
    "LLAMA_ARG_REPACK", "LLAMA_ARG_MOE_CACHE_MIB", "LLAMA_ARG_MOE_CACHE_CPU_SHARE",
    "LLAMA_ARG_NO_HOST", "LLAMA_MOE_CACHE_TRACE",
])
def test_native_cache_overrides_cannot_escape_runtime_identity(monkeypatch, env):
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        _cmd()


def test_v111_cache_flag_must_be_advertised():
    with pytest.raises(RuntimeError, match="required"):
        _cmd(_CACHE_CFG, help_text="--lazy-mode MODE\n--cpu-moe\n--no-repack")


def test_v111_invalid_repack_cache_combination_precedes_binary_probe():
    def unexpected_probe(_):
        pytest.fail("invalid cache combination must be rejected before probing the binary")

    with pytest.raises(ValueError, match="repack off"):
        build_llama_server_command(
            binary="/tmp/server", model_path="/tmp/model.gguf", mmproj_path=None,
            host="127.0.0.1", port=8091,
            cfg={**_CACHE_CFG, "llama_server_repack_mode": "on"},
            compatibility=_compat(), v1_help_runner=unexpected_probe,
        )
