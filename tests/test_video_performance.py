from local_llm_server.video_performance import begin_capture, finish_capture, parse_native_log


def test_native_timings_and_loading_are_not_double_counted():
    text = """[I] loading tensors completed, taking 1.20s (read: 0.80s, memcpy: 0.00s)
[I] get_learned_condition completed, taking 32.45s
[I] generate_video 512x288x33
[I] loading tensors completed, taking 0.40s (read: 0.20s, memcpy: 0.00s)
[I] loading tensors completed, taking 0.61s (read: 0.40s, memcpy: 0.00s)
[I] sampling completed, taking 411.27s
[I] generating latent video completed, taking 411.27s
[I] ltx_audio_vae build cached graph cut plan done
[I] ltx audio vae decode completed, taking 2.69s
[I] decoding audio latent completed, taking 2.69s
[I] ltx_video_vae build cached graph cut plan done
[I] decode_first_stage completed, taking 526.74s
[I] generate_video completed in 973.22s
"""
    report = parse_native_log(text)
    assert report["status"] == "complete"
    assert report["phase_seconds"] == {"text_encoding": 32.45, "diffusion": 411.27,
                                       "audio_vae": 2.69, "video_vae": 526.74, "total": 973.22}
    assert report["tensor_loading"]["diffusion"] == {"operations": 2, "loading_seconds": 1.01, "read_seconds": 0.6}
    assert parse_native_log(text + text)["status"] == "ambiguous"


def test_capture_slices_only_job_and_preserves_samples(tmp_path):
    log = tmp_path / "source.log"
    log.write_text("previous generation\n")
    capture = begin_capture(log)
    capture["samples"] = [{"elapsed_seconds": 1, "available_memory_bytes": 100, "native_rss_bytes": 20}]
    with log.open("a") as stream:
        stream.write("generate_video completed in 2.5s\n")
    folder = tmp_path / "job"
    folder.mkdir()
    report = finish_capture(capture, log, folder)
    assert report["phase_seconds"]["total"] == 2.5
    assert report["min_available_memory_bytes"] == 100
    assert report["max_native_rss_bytes"] == 20
    assert report["max_swap_used_bytes"] is None
    assert (folder / "runtime.log").read_text() == "generate_video completed in 2.5s\n"


def test_truncated_log_is_unavailable(tmp_path):
    log = tmp_path / "source.log"
    log.write_text("prior generation with a long log")
    capture = begin_capture(log)
    log.write_text("new")
    assert finish_capture(capture, log, tmp_path)["status"] == "unavailable"


def test_gpu_and_swap_parsers_preserve_unavailable():
    import plistlib

    from local_llm_server.video_performance import parse_gpu_utilization, parse_swap_counters

    data = {"PerformanceStatistics": {"Device Utilization %": 75}}
    assert parse_gpu_utilization(plistlib.dumps([data])) == 75
    assert parse_gpu_utilization(plistlib.dumps([data, data])) is None
    assert parse_gpu_utilization(plistlib.dumps([])) is None
    assert parse_gpu_utilization(b"invalid") is None
    assert parse_swap_counters("page size of 16384 bytes\nSwapins: 10.\nSwapouts: 20.\n") == {
        "swapin_bytes": 163840, "swapout_bytes": 327680,
    }
    assert parse_swap_counters("page size of 16384 bytes\nSwapins: 0.\n") == {
        "swapin_bytes": 0, "swapout_bytes": None,
    }


def test_import_matches_historical_dimensions_and_duration(tmp_path):
    import json

    from local_llm_server.video_performance import import_historical_log

    job_id = "a" * 32
    folder = tmp_path / job_id
    folder.mkdir()
    job = {"id": job_id, "status": "completed", "started": 1000, "completed": 11000,
           "request": {"width": 512, "height": 288, "video_frames": 33}}
    (folder / "job.json").write_text(json.dumps(job))
    (folder / "video.webm").write_bytes(b"fixture")
    log = tmp_path / "source.log"
    log.write_text("generate_video 512x288x33\nsampling completed, taking 5s\ngenerate_video completed in 10s\n")
    result = import_historical_log(tmp_path, job_id, log)
    assert result["phase_seconds"]["total"] == 10
    assert result["sample_count"] == 0
    assert result["timing_source"] == "operator_imported_native_log"
    assert json.loads((folder / "job.json").read_text())["performance"]["phase_seconds"]["diffusion"] == 5


def test_live_phases_are_incremental_and_never_guessed(tmp_path):
    from local_llm_server.video_performance import update_live_phase

    log = tmp_path / "runtime.log"
    log.write_text("ltx_video_vae build from previous run\n")
    capture = begin_capture(log)
    assert update_live_phase(capture, log) is None
    with log.open("a") as stream:
        stream.write("get_learned_condition started\nltxav bu")
    assert update_live_phase(capture, log)["phase"] == "text_encoding"
    with log.open("a") as stream:
        stream.write("ild cached graph cut plan\n")
    assert update_live_phase(capture, log)["phase"] == "diffusion"
    with log.open("a") as stream:
        stream.write("ltx_video_vae build cached graph cut plan\n")
    assert update_live_phase(capture, log)["phase"] == "video_vae"
    with log.open("a") as stream:
        stream.write("decode_first_stage completed, taking 10s\n")
    assert update_live_phase(capture, log)["phase"] == "saving"


def test_native_release_events_are_cumulative_not_net_reclamation():
    report = parse_native_log(
        "get_learned_condition completed, taking 1s\n"
        "generate_video 512x288x33\n"
        "model manager released compute params ( 32.50 MB, 4 tensors, 2 blocks) from MTL0 --- file:1\n"
        "model manager released compute params ( 32.50 MB, 4 tensors, 2 blocks) from MTL0 --- file:1\n"
        "model manager released params backend buffers ( 10.00 MB, 3 tensors, 1 blocks, RAM) from CPU --- file:1\n"
        "generate_video completed in 10s\n"
    )
    assert report["native_buffer_releases"]["diffusion"]["compute"] == {
        "events": 2, "reported_released_mib": 65.0, "tensors": 8, "blocks": 4,
    }
    assert report["native_buffer_releases"]["diffusion"]["parameter_storage"]["reported_released_mib"] == 10
    assert parse_native_log("generate_video completed in 1s")["native_buffer_releases"] is None
