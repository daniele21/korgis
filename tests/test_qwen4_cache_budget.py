from dataclasses import replace

import pytest

from local_llm_server.memory_envelope import MemoryComponent, MemoryEnvelope
from local_llm_server.qwen4_cache_budget import plan_cache

_MIB = 1024**2
_NAMES = ("static_weights", "ple_working_set", "context_cache", "compute_peak",
          "host_maps_and_scales", "io_staging", "kernel_page_cache", "runtime_overhead")


def _mandatory():
    return MemoryEnvelope("candidate", tuple(MemoryComponent(name, 100*_MIB, "synthetic")
                                              for name in _NAMES))


def _plan(mandatory=None, **kw):
    args = dict(host_available_bytes=2000*_MIB, metal_working_set_bytes=1900*_MIB,
                configured_usable_bytes=1800*_MIB, reserve_bytes=100*_MIB,
                minimum_cache_bytes=200*_MIB, requested_cache_bytes=1200*_MIB)
    return plan_cache(mandatory or _mandatory(), **(args | kw))


def test_cache_sizing_reserves_mandatory_first_and_uses_tightest_cap():
    result = _plan()
    assert result.status == "planned"
    assert result.runtime_ceiling_bytes == 1700*_MIB
    assert result.mandatory_bytes == 800*_MIB
    assert result.candidate_cache_bytes == 900*_MIB
    assert not result.as_dict()["load_authorized"]
    assert not result.as_dict()["admission_discount_allowed"]
    assert not result.as_dict()["device_memory_safety_claim"]


@pytest.mark.parametrize("kwargs,reason", [
    ({"metal_working_set_bytes": None}, "capacity_unavailable"),
    ({"host_available_bytes": 700*_MIB}, "mandatory_exceeds_capacity"),
    ({"configured_usable_bytes": 1099*_MIB}, "minimum_cache_does_not_fit"),
    ({"requested_cache_bytes": 199*_MIB + 1}, "minimum_cache_does_not_fit"),
])
def test_cache_sizing_fails_closed(kwargs, reason):
    result = _plan(**kwargs)
    assert result.reason == reason
    assert result.candidate_cache_bytes is None


def test_cache_sizing_refuses_unknown_duplicate_or_overridden_components():
    env = _mandatory()
    for changed in (
        replace(env, components=env.components[:-1]),
        replace(env, components=env.components + env.components[:1]),
        replace(env, components=env.components[:-1] + (replace(env.components[-1], bytes=None),)),
        replace(env, override_total_bytes=1),
    ):
        assert _plan(changed).reason == "mandatory_bounds_unavailable"


def test_invalid_numbers():
    with pytest.raises(ValueError):
        _plan(reserve_bytes=-1)
    with pytest.raises(ValueError):
        _plan(host_available_bytes=True)
