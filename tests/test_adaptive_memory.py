import pytest

from local_llm_server.adaptive_memory import GIB, plan_memory
from local_llm_server.resources import ResourceValue, ResourceValueSource, SystemResourceSnapshot
from local_llm_server.video_runtime import ARTIFACTS, launch_command
from local_llm_server.video_studio_api import VideoRequest, native_payload


def snapshot(total=32, available=26):
    def value(x):
        return ResourceValue(x * GIB, ResourceValueSource.MEASURED, "bytes")
    return SystemResourceSnapshot(0, "darwin", value(total), value(available))


def test_automatic_does_not_disable_native_autofit():
    plan = plan_memory(snapshot())
    assert plan.budget_gib == 22
    assert "--auto-fit" in plan.arguments()
    assert "--params-backend" not in plan.arguments()
    assert "--offload-to-cpu" not in plan.arguments()
    assert plan.public()["scope"] == "startup_plan_not_effective_residency"


def test_budget_uses_shared_memory_and_headroom():
    assert plan_memory(snapshot(32, 18)).budget_gib == 14
    with pytest.raises(ValueError):
        plan_memory(snapshot(), budget_gib=30)
    assert plan_memory(snapshot(32, 10), budget_gib=22).warnings
    with pytest.raises(ValueError):
        plan_memory(snapshot(32, 5))


def test_explicit_profiles_and_prefetch():
    perf = plan_memory(snapshot(), "performance")
    assert perf.placement == {"diffusion": "metal", "te": "disk", "vae": "metal"}
    low = plan_memory(snapshot(), "low-memory")
    assert "--disable-prefetch" in low.arguments()
    assert "--auto-fit" not in low.arguments()
    assert "--disable-prefetch" not in plan_memory(snapshot(), "low-memory", prefetch=True).arguments()


def test_runtime_command_requires_artifacts(tmp_path):
    plan = plan_memory(snapshot())
    with pytest.raises(ValueError, match="artifact"):
        launch_command(tmp_path / "sd-server", tmp_path, 8095, plan)
    for relative in ARTIFACTS.values():
        p = tmp_path / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    command = launch_command(tmp_path / "sd-server", tmp_path, 8095, plan)
    assert "--audio-vae" in command
    assert command[-4:] == ["--listen-ip", "127.0.0.1", "--listen-port", "8095"]


def test_per_job_tiling():
    temporal = native_payload(VideoRequest(prompt="cat", spatial_tiling=False))
    assert temporal["vae_tiling_params"] == {"enabled": False, "temporal_tiling": True}
    custom = native_payload(VideoRequest(prompt="cat", tile_size=512, tile_overlap=.25))
    assert custom["vae_tiling_params"]["tile_size_w"] == 512
    assert custom["vae_tiling_params"]["target_overlap"] == .25


def test_automatic_low_memory_error_is_actionable():
    with pytest.raises(ValueError, match=r"6\.0 GiB available.*requires at least 8 GiB"):
        plan_memory(snapshot(32, 6))


def test_compression_is_observed_but_not_double_counted():
    from dataclasses import replace

    snap = replace(snapshot(32, 18),
                   compressed_physical_bytes=ResourceValue(3 * GIB, ResourceValueSource.MEASURED, "bytes"),
                   compressed_logical_bytes=ResourceValue(8 * GIB, ResourceValueSource.MEASURED, "bytes"),
                   swap_used_bytes=ResourceValue(GIB, ResourceValueSource.ESTIMATED, "bytes"))
    plan = plan_memory(snap)
    assert plan.budget_gib == 14
    assert plan.public()["compressed_physical_gib"] == 3
    assert plan.public()["compressed_logical_gib"] == 8
    assert any("Compressor occupies" in w for w in plan.warnings)
    assert any("swap occupancy" in w for w in plan.warnings)


def test_forced_startup_uses_fixed_low_memory_plan():
    plan = plan_memory(snapshot(32, 6), "performance", None, True, force_low_memory=True)
    assert plan.profile == "low-memory"
    assert plan.budget_gib == 8
    assert plan.prefetch is False
    assert plan.public()["force_low_memory"] is True
    assert "--disable-prefetch" in plan.arguments()
    assert "diffusion=disk,te=disk,vae=cpu" in plan.arguments()
    with pytest.raises(ValueError, match="physical RAM"):
        plan_memory(snapshot(4, 2), force_low_memory=True)


def test_forced_budget_can_be_tuned_without_exceeding_physical_ceiling():
    assert plan_memory(snapshot(32, 6), budget_gib=12, force_low_memory=True).budget_gib == 12
    with pytest.raises(ValueError):
        plan_memory(snapshot(32, 6), budget_gib=23, force_low_memory=True)
    with pytest.raises(ValueError):
        plan_memory(snapshot(16, 6), budget_gib=13, force_low_memory=True)


def test_metal_kernel_options_are_independent_and_recorded():
    base = plan_memory(snapshot(), "performance", 22, False)
    assert base.placement == {"diffusion": "metal", "te": "disk", "vae": "metal"}
    assert "off,diffusion=on" in base.arguments()
    assert "--conv-direct" not in base.arguments()
    direct = plan_memory(snapshot(), "performance", 22, False, vae_direct_convolution=True)
    assert "auto,vae=on" in direct.arguments()
    assert "off,diffusion=on" in direct.arguments()
    assert direct.public()["vae_direct_convolution"] is True
    flash = plan_memory(snapshot(), "performance", 22, False, extended_flash_attention=True)
    assert "auto,diffusion=on" in flash.arguments()
    assert "--conv-direct" not in flash.arguments()
    assert flash.public()["extended_flash_attention"] is True


def test_forced_streaming_preserves_kernel_options():
    plan = plan_memory(snapshot(32, 13), "performance", 22, True,
                       force_low_memory=True, vae_direct_convolution=True)
    assert plan.profile == "low-memory"
    assert plan.prefetch is False
    assert "diffusion=disk,te=disk,vae=cpu" in plan.arguments()
    assert "auto,vae=on" in plan.arguments()
    assert plan.public()["vae_direct_convolution"] is True


def test_residency_trace_is_opt_in_and_does_not_change_placement():
    base = plan_memory(snapshot(), "low-memory", 22, False)
    traced = plan_memory(snapshot(), "low-memory", 22, False, residency_trace=True)
    assert "--log-level" not in base.arguments()
    assert traced.arguments() == base.arguments() + ["--log-level", "debug"]
    assert traced.public()["residency_trace"] is True
    assert traced.placement == base.placement


def test_quantized_encoder_is_explicit_and_never_falls_back(tmp_path):
    from local_llm_server.video_runtime import TEXT_ENCODERS

    plan = plan_memory(snapshot())
    for relative in ARTIFACTS.values():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Q8_0 encoder not installed"):
        launch_command(tmp_path / "sd-server", tmp_path, 8095, plan, text_encoder="q8_0")
    q8 = tmp_path / TEXT_ENCODERS["q8_0"]
    q8.write_bytes(b"bad")
    with pytest.raises(ValueError, match="not a GGUF"):
        launch_command(tmp_path / "sd-server", tmp_path, 8095, plan, text_encoder="q8_0")
    q8.write_bytes(b"GGUFfixture")
    command = launch_command(tmp_path / "sd-server", tmp_path, 8095, plan, text_encoder="q8_0")
    assert command[command.index("--llm") + 1] == str(q8)
    baseline = launch_command(tmp_path / "sd-server", tmp_path, 8095, plan)
    assert baseline[baseline.index("--llm") + 1] == str(tmp_path / TEXT_ENCODERS["bf16"])
