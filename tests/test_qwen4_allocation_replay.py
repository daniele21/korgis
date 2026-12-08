from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from local_llm_server import qwen4_allocation_replay as replay
from local_llm_server.resource_manager import AdmissionDecision


def plan():
    rows = [{"component": name, "bytes": size, "host_buffer": False}
            for name, size in (("model", 300*replay._MIB), ("kv_recurrent", 8*replay._MIB),
                               ("cache_staging", 16*replay._MIB), ("compute", 4*replay._MIB))]
    return {"event": "plan", "fixture": False, "total_bytes": sum(r["bytes"] for r in rows),
            "rows": rows}


def test_plan_is_bounded_and_complete():
    steps = replay.plan_steps(plan())
    assert steps[0] == ("model", False, 256*replay._MIB)
    assert steps[1] == ("model", False, 44*replay._MIB)
    assert len(steps) == 5
    with pytest.raises(ValueError):
        replay.plan_steps(plan() | {"fixture": True})
    bad = plan()
    bad["rows"][0]["bytes"] = replay._TOTAL+1
    with pytest.raises(ValueError):
        replay.plan_steps(bad)


def test_never_grants_a_refused_buffer():
    manager = Mock()
    manager.commit.return_value = SimpleNamespace(decision=AdmissionDecision.ADMIT)
    manager.reserve.return_value = SimpleNamespace(decision=AdmissionDecision.REJECT, reason="refused")
    channel = Mock()
    channel.receive.side_effect = [plan(), {"event":"request","id":1,"bytes":replay._CHUNK}]
    report = {}
    with pytest.raises(ValueError, match="buffer_reservation_refused"):
        replay.run_protocol(channel, manager, report=report, observe=lambda: {}, permit=Mock())
    channel.send.assert_called_once_with("begin")
    assert report["admission_refusal"] == "refused"


def test_all_reservations_committed_before_release(monkeypatch):
    steps = replay.plan_steps(plan())
    held = 0
    events = [plan()]
    for i, (_, _, size) in enumerate(steps, 1):
        held += size
        events.extend([{"event":"request","id":i,"bytes":size},
                       {"event":"allocated","id":i,"held_bytes":held,"footprint_bytes":held+1}])
    events.extend([{"event":"held","id":len(steps),"held_bytes":held,"footprint_bytes":held+1},
                   {"event":"released","id":len(steps),"held_bytes":0,"footprint_bytes":1}])
    channel, manager = Mock(), Mock()
    channel.receive.side_effect = events
    manager.commit.return_value = manager.reserve.return_value = SimpleNamespace(decision=AdmissionDecision.ADMIT)
    report = {"stages":[]}
    monkeypatch.setattr(replay.time, "sleep", lambda _: None)
    replay.run_protocol(channel, manager, report=report, observe=lambda: {}, permit=Mock())
    assert len(report["stages"]) == len(steps)
    assert manager.commit.call_count == len(steps)+1
    assert channel.send.call_args_list[-1].args == ("release",)
    assert report["released"]["held_bytes"] == 0


def test_native_phase_checks_held_and_footprint():
    event = {"event":"allocated","id":1,"held_bytes":100,"footprint_bytes":200}
    assert replay.validate_phase(event,"allocated",1,100,100,200) == 100
    with pytest.raises(ValueError):
        replay.validate_phase(event,"allocated",1,100,100,199)
    with pytest.raises(ValueError):
        replay.validate_phase(event | {"id":2},"allocated",1,100,100,200)


def test_triggering_observation_is_retained_and_native_normal_never_overrides_guard():
    normal = {"derived_pressure": "normal", "available_memory_source": "measured",
              "swap_source": "measured", "available_memory_bytes": 8*1024**3,
              "swap_used_bytes": 0, "native_pressure_level": 1, "native_pressure_source": "measured"}
    report = {"minimum_available_bytes": normal["available_memory_bytes"],
              "maximum_swap_bytes": 0, "first_guard_failure": None}
    blocked = normal | {"derived_pressure": "elevated", "available_memory_bytes": 6*1024**3}
    with pytest.raises(ValueError, match="native_host_pressure_or_headroom"):
        replay.record_guard_sample(report, blocked, normal, 2*1024**3)
    assert report["minimum_available_bytes"] == 6*1024**3
    assert report["first_guard_failure"] == blocked
    replay.record_guard_sample(report, normal, normal, 2*1024**3)
    assert report["first_guard_failure"] == blocked


def test_native_kernel_warning_adds_guard_even_when_derived_is_normal():
    host = {"derived_pressure": "normal", "available_memory_source": "measured",
            "swap_source": "measured", "available_memory_bytes": 8*1024**3,
            "swap_used_bytes": 0, "native_pressure_level": 2, "native_pressure_source": "measured"}
    report = {"minimum_available_bytes": host["available_memory_bytes"],
              "maximum_swap_bytes": 0, "first_guard_failure": None}
    with pytest.raises(ValueError, match="native_kernel_pressure_elevated"):
        replay.record_guard_sample(report, host, host, 2*1024**3)
    assert report["first_guard_failure"] == host


def test_shadow_preflight_observes_three_samples_without_reserving():
    observer, manager = Mock(), Mock()
    observer.snapshot.side_effect = ["first", "second", "third"]
    sleep = Mock()
    manager.preview_memory_window.return_value = {"assessment": "blocked"}
    assert replay.preflight_window(observer, manager, sleep=sleep) == {"assessment": "blocked"}
    manager.preview_memory_window.assert_called_once_with(
        ["first","second","third"], candidate_bytes=(64*replay._MIB,128*replay._MIB,replay._CHUNK))
    manager.reserve.assert_not_called()
    assert sleep.call_count == 2


def test_replay_guard_rejects_missing_native_pressure_after_preflight():
    host = {"derived_pressure": "normal", "available_memory_source": "measured",
            "swap_source": "measured", "available_memory_bytes": 8*1024**3,
            "swap_used_bytes": 0, "native_pressure_level": None, "native_pressure_source": "unavailable"}
    report = {"minimum_available_bytes": host["available_memory_bytes"],
              "maximum_swap_bytes": 0, "first_guard_failure": None}
    with pytest.raises(ValueError, match="native_kernel_pressure_unavailable"):
        replay.record_guard_sample(report, host, host, 2*1024**3)
    assert report["first_guard_failure"] == host


def warning_host():
    return {"derived_pressure": "elevated", "native_pressure_level": 2,
            "native_pressure_source": "measured", "available_memory_source": "measured",
            "swap_source": "measured", "total_memory_bytes": 32*1024**3,
            "available_memory_bytes": 5*1024**3, "swap_used_bytes": 9*1024**3,
            "compressor_physical_bytes": 10*1024**3, "compressor_logical_bytes": 16*1024**3,
            "pageouts_bytes": 100*replay._MIB, "swapouts_bytes": 200*replay._MIB}


def test_warning_mode_permits_stable_warning_and_existing_swap():
    host = warning_host()
    replay.require_warning_host(host, host, host, replay._WARNING_FLOOR)


@pytest.mark.parametrize("changes,reason", [
    ({"native_pressure_level":4}, "warning_replay_critical_pressure"),
    ({"derived_pressure":"critical"}, "warning_replay_critical_pressure"),
    ({"available_memory_bytes":3*1024**3}, "warning_replay_headroom_floor"),
    ({"native_pressure_level":None}, "warning_replay_pressure_unavailable"),
    ({"swap_used_bytes":10*1024**3}, "warning_replay_paging_growth"),
    ({"pageouts_bytes":300*replay._MIB}, "warning_replay_paging_growth"),
    ({"swapouts_bytes":199*replay._MIB}, "warning_replay_counter_reset"),
])
def test_warning_mode_retains_hard_stops(changes,reason):
    host = warning_host()
    with pytest.raises(ValueError, match=reason):
        replay.require_warning_host(host | changes, host, host, replay._WARNING_FLOOR)


def test_warning_manager_is_isolated_and_preserves_pending_budget_and_release():
    from local_llm_server.resource_manager import ResourceManager, ReservationKind
    from local_llm_server.resources import ResourceBudget, ResourceValue, ResourceValueSource, SystemResourceSnapshot, NativeMemoryEvidence
    def measured(value, unit="bytes"):
        return ResourceValue(value, ResourceValueSource.MEASURED, unit)
    sample = SystemResourceSnapshot(
        captured_at_monotonic=1, platform="darwin",
        total_memory_bytes=measured(32*1024**3), available_memory_bytes=measured(5*1024**3),
        native_memory=NativeMemoryEvidence(pressure_level=measured(2,"level")))
    observer = SimpleNamespace(snapshot=lambda: sample)
    budget = ResourceBudget(512*replay._MIB)
    ordinary = ResourceManager(budget, host_observer=observer)
    experimental = replay._WarningReplayManager(budget, host_observer=observer)
    assert ordinary.reserve("normal",256*replay._MIB).decision is AdmissionDecision.REJECT
    with pytest.raises(ValueError, match="transient_only"):
        experimental.reserve("resident", 256*replay._MIB)
    assert experimental.reserve("one",256*replay._MIB,kind=ReservationKind.TRANSIENT).decision is AdmissionDecision.ADMIT
    assert experimental.commit("one").decision is AdmissionDecision.ADMIT
    assert experimental.reserve("over",257*replay._MIB,kind=ReservationKind.TRANSIENT).decision is AdmissionDecision.REJECT
    assert experimental.release("one")
    assert not experimental.snapshot()


def test_warning_preflight_accepts_stable_window_and_refuses_active_paging():
    host = warning_host()
    rows = [host | {"available_bytes": host["available_memory_bytes"],
                    "total_bytes":host["total_memory_bytes"],"captured_at_monotonic":10+i}
            for i in range(3)]
    result = replay.warning_preflight({"samples":rows}, replay._WARNING_FLOOR)
    assert result["eligible"]
    rows[1]["pageouts_bytes"] += 448*1024
    rows[2]["pageouts_bytes"] += 448*1024
    result = replay.warning_preflight({"samples":rows}, replay._WARNING_FLOOR)
    assert result["eligible"] and result["paging_growth_bytes"] == 448*1024
    rows[2]["pageouts_bytes"] += 16384
    result = replay.warning_preflight({"samples":rows}, replay._WARNING_FLOOR)
    assert not result["eligible"] and result["reason"] == "warning_replay_paging_not_settled"


def test_warning_compression_growth_is_observed_not_automatic_refusal():
    host = warning_host()
    replay.require_warning_host(host | {"compressor_physical_bytes":11*1024**3},
                                host, host, replay._WARNING_FLOOR)


def test_stage_stabilizes_after_initial_compression():
    host = warning_host()
    mib = replay._MIB
    values = [0, 400, 600, 610, 612]
    observe = Mock(side_effect=[host | {"compressor_physical_bytes":host["compressor_physical_bytes"]+n*mib}
                                for n in values])
    sleep = Mock()
    result = replay.settle_warning_stage(observe, sleep=sleep)
    assert result["stable"]
    assert len(result["samples"]) == 5
    assert sleep.call_count == 4


def test_sustained_compression_defers_next_grant():
    host = warning_host()
    observe = Mock(side_effect=[host | {"compressor_physical_bytes":host["compressor_physical_bytes"]+i*100*replay._MIB}
                                for i in range(replay._SETTLE_SAMPLES)])
    result = replay.settle_warning_stage(observe, sleep=Mock())
    assert not result["stable"]
    assert len(result["samples"]) == replay._SETTLE_SAMPLES


def test_unstable_metadata_prevents_begin():
    manager, channel = Mock(), Mock()
    manager.commit.return_value = SimpleNamespace(decision=AdmissionDecision.ADMIT)
    channel.receive.return_value = plan()
    report = {}
    with pytest.raises(ValueError, match="warning_replay_stage_not_stable"):
        replay.run_protocol(channel, manager, report=report, observe=Mock(), permit=Mock(),
                            settle=lambda observe: {"stable":False,"samples":[]})
    channel.send.assert_not_called()
    manager.reserve.assert_not_called()
    assert report["stabilization"][0]["stage"] == "metadata"


def test_settle_does_not_swallow_guard_failure():
    observe = Mock(side_effect=ValueError("warning_replay_critical_pressure"))
    with pytest.raises(ValueError, match="warning_replay_critical_pressure"):
        replay.settle_warning_stage(observe, sleep=Mock())


@pytest.mark.parametrize("field,increment,reason", [
    ("pageouts_bytes",5*replay._MIB,"warning_replay_preexisting_paging"),
    ("swap_used_bytes",2*replay._MIB,"warning_replay_preexisting_paging"),
    ("swapouts_bytes",2*replay._MIB,"warning_replay_paging_not_settled"),
    ("native_pressure_level",2,"warning_replay_critical_pressure"),
])
def test_preflight_hard_refusals(field,increment,reason):
    host = warning_host()
    rows = [host | {"available_bytes": host["available_memory_bytes"],
                    "total_bytes":host["total_memory_bytes"],"captured_at_monotonic":10+i}
            for i in range(3)]
    rows[-1][field] += increment
    result = replay.warning_preflight({"samples":rows},replay._WARNING_FLOOR)
    assert not result["eligible"] and result["reason"] == reason


def test_preflight_waits_for_quiet_tail_without_resetting_baseline():
    host = warning_host()
    rows = [host | {"available_bytes":host["available_memory_bytes"],
                    "total_bytes":host["total_memory_bytes"],"captured_at_monotonic":10+i,
                    "pageouts_bytes":host["pageouts_bytes"]+n*16384}
            for i,n in enumerate([0,1,2,2])]
    observer,manager,sleep = Mock(),Mock(),Mock()
    observer.snapshot.side_effect = rows
    manager.preview_memory_window.side_effect = lambda samples, **kwargs: {"samples":list(samples)}
    window = replay.preflight_window(observer,manager,sleep=sleep,warning_reserve=replay._WARNING_FLOOR)
    assert len(window["samples"]) == 4
    assert replay.warning_preflight(window,replay._WARNING_FLOOR)["paging_growth_bytes"] == 32768
    manager.reserve.assert_not_called()


def test_preflight_refuses_persistent_paging_after_maximum_window():
    host = warning_host()
    rows = [host | {"available_bytes":host["available_memory_bytes"],
                    "total_bytes":host["total_memory_bytes"],"captured_at_monotonic":10+i,
                    "pageouts_bytes":host["pageouts_bytes"]+i*16384}
            for i in range(replay._SETTLE_SAMPLES)]
    observer,manager,sleep = Mock(),Mock(),Mock()
    observer.snapshot.side_effect = rows
    manager.preview_memory_window.side_effect = lambda samples, **kwargs: {"samples":list(samples)}
    window = replay.preflight_window(observer,manager,sleep=sleep,warning_reserve=replay._WARNING_FLOOR)
    assert len(window["samples"]) == replay._SETTLE_SAMPLES
    assert not replay.warning_preflight(window,replay._WARNING_FLOOR)["eligible"]
    manager.reserve.assert_not_called()

@pytest.mark.parametrize(("changes", "reason"), [
    ({}, None),
    ({"available_memory_bytes": 4 * 1024**3 - 1}, "native_host_pressure_or_headroom"),
    ({"available_memory_bytes": 4 * 1024**3, "total_memory_bytes": 40 * 1024**3}, "native_host_pressure_or_headroom"),
    ({"native_pressure_level": 2}, "native_kernel_pressure_elevated"),
    ({"native_pressure_level": 4}, "native_kernel_pressure_elevated"),
    ({"native_pressure_level": None}, "native_kernel_pressure_unavailable"),
    ({"available_memory_source": "unavailable"}, "native_host_pressure_or_headroom"),
    ({"swap_used_bytes": 129 * 1024**2}, "native_swap_growth"),
])
def test_ready_http_uses_ten_percent_with_independent_hard_guards(changes, reason):
    gib = 1024**3
    baseline = {
        "derived_pressure": "normal", "total_memory_bytes": 32 * gib,
        "available_memory_bytes": 8 * gib, "available_memory_source": "measured",
        "swap_used_bytes": 0, "swap_source": "measured",
        "native_pressure_level": 1, "native_pressure_source": "measured",
    }
    sample = baseline | {"available_memory_bytes": 6 * gib, "derived_pressure": "elevated"} | changes
    report = {"first_guard_failure": None}
    if reason is None:
        replay.record_guard_sample(report, sample, baseline, 4 * gib, active_http=True)
        assert report["first_guard_failure"] is None
    else:
        with pytest.raises(ValueError, match=reason):
            replay.record_guard_sample(report, sample, baseline, 4 * gib, active_http=True)
        assert report["first_guard_failure"] == sample
