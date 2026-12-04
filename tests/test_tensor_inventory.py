import json
import struct

from local_llm_server.tensor_inventory import inspect_tensor_file
from local_llm_server.video_memory import describe_video_memory, summarize_phase_samples
from local_llm_server.video_runtime import ARTIFACTS


def test_safetensors_metadata_only(tmp_path):
    path = tmp_path / "test.safetensors"
    header = json.dumps({"x": {"dtype": "BF16", "shape": [4, 8],
                               "data_offsets": [0, 64]}}).encode()
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(header)) + header)
        stream.truncate(stream.tell() + 64)
    result = inspect_tensor_file(path)
    assert result["status"] == "described"
    assert result["tensor_payload_bytes"] == 64
    assert result["largest_tensor_bytes"] == 64
    assert result["artifact_identity_verified"] is False
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1)
    assert inspect_tensor_file(path)["status"] == "unavailable"


def test_gguf_metadata_only(tmp_path):
    path = tmp_path / "test.gguf"
    name = b"weight"
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
              + struct.pack("<Q", len(name)) + name
              + struct.pack("<IQIQ", 1, 256, 12, 0))
    header += b"\x00" * (-len(header) % 32)
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate(len(header) + 144)
    result = inspect_tensor_file(path)
    assert result["tensor_payload_bytes"] == 144
    assert result["tensor_types"] == {"12": 1}
    with path.open("r+b") as stream:
        stream.truncate(len(header) + 143)
    assert inspect_tensor_file(path)["status"] == "unavailable"


def test_missing_artifacts_never_authorize_load(tmp_path):
    report = describe_video_memory(tmp_path, {
        "backend_budget_gib": 22, "placement": {"te": "disk", "diffusion": "disk", "vae": "cpu"},
    })
    assert len(report["artifacts"]) == len(ARTIFACTS)
    assert report["artifact_disk_bytes"] is None
    assert report["load_authorized"] is False
    assert report["resident_discount_applied"] is False
    assert not report["phases"]["diffusion"]["envelope"]["complete"]
    assert report["phases"]["diffusion"]["serialized_weights_exceed_backend_budget"] is None


def test_phase_resources_use_only_explicitly_tagged_samples():
    report = summarize_phase_samples([
        {"native_rss_bytes": 1000},
        {"observed_phase": "diffusion", "native_rss_bytes": 100, "available_memory_bytes": 20},
        {"observed_phase": "diffusion", "native_rss_bytes": 200, "available_memory_bytes": 10},
        {"observed_phase": "video_vae", "native_rss_bytes": 50},
    ])
    assert report["unattributed_samples"] == 1
    assert report["phases"]["diffusion"]["max_sampled_native_rss_bytes"] == 200
    assert report["phases"]["diffusion"]["min_sampled_available_bytes"] == 10
    assert report["phases"]["video_vae"]["min_sampled_available_bytes"] is None
