import json

import pytest

from local_llm_server.qwen4_candidate_fit import parse_candidate_fit, diagnostic_budget, _eligible
from local_llm_server.resource_policy import ResourcePolicySettings

_MIB = 1024**2


def _native():
    return dict(schema="korgis-qwen4-candidate-fit-v1", no_alloc=True,
        inference_exercised=False, file_only_geometry=False, context_tokens=1024, ubatch_tokens=8,
        cache_requested_bytes=1024*_MIB, model_buffer_estimate_bytes=33000*_MIB,
        kv_recurrent_estimate_bytes=88*_MIB, moe_cache_and_staging_estimate_bytes=900*_MIB,
        compute_buffer_estimate_bytes=140*_MIB, device_available_bytes=20000*_MIB,
        device_recommended_bytes=22000*_MIB)


def test_separated_estimates_remain_non_physical():
    native = parse_candidate_fit(json.dumps(_native()), ctx_size=1024, cache_mib=1024)
    host = {"available_memory_bytes": 8000*_MIB, "available_memory_source": "measured"}
    budget = diagnostic_budget(native, host, ResourcePolicySettings())
    assert budget["mandatory"]["complete"] is False
    assert len(budget["mandatory"]["unavailable_components"]) == 8
    assert budget["plan"]["reason"] == "mandatory_bounds_unavailable"
    assert budget["plan"]["candidate_cache_bytes"] is None
    assert budget["plan"]["load_authorized"] is False
    assert budget["plan"]["admission_discount_allowed"] is False


@pytest.mark.parametrize("change", [
    {"no_alloc": False}, {"inference_exercised": True}, {"ubatch_tokens": 9},
    {"context_tokens": 8192}, {"cache_requested_bytes": 0},
    {"kv_recurrent_estimate_bytes": None}, {"compute_buffer_estimate_bytes": True},
    {"device_available_bytes": 23000*_MIB}, {"private_path": "/private/model"},
])
def test_bad_candidate_output(change):
    with pytest.raises(ValueError):
        parse_candidate_fit(json.dumps(_native() | change), ctx_size=1024, cache_mib=1024)


def test_host_requires_measured_counters_and_headroom():
    host = {"derived_pressure": "normal", "available_memory_source": "measured",
            "available_memory_bytes": 3*1024**3, "swap_source": "measured", "swap_used_bytes": 0}
    assert _eligible(host)
    assert not _eligible(host | {"swap_source": "unavailable"})
    assert not _eligible(host | {"available_memory_bytes": _MIB})
    assert not _eligible(host | {"derived_pressure": "warning"})


def test_file_only_geometry_is_explicit_and_never_admits():
    native = _native() | {"file_only_geometry": True, "model_buffer_estimate_bytes": 2900*_MIB}
    with pytest.raises(ValueError):
        parse_candidate_fit(json.dumps(native), ctx_size=1024, cache_mib=1024)
    parsed = parse_candidate_fit(json.dumps(native), ctx_size=1024, cache_mib=1024, file_only=True)
    result = diagnostic_budget(parsed, {"available_memory_bytes": 8000*_MIB, "available_memory_source": "measured"}, ResourcePolicySettings())
    assert result["plan"]["candidate_cache_bytes"] is None
    assert result["plan"]["load_authorized"] is False
