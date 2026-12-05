from __future__ import annotations

import pytest

from local_llm_server.resource_manager import (
    AdmissionDecision,
    ReservationState,
    ResourceManager,
)
from local_llm_server.resources import ResourceBudget


def test_reservation_fits_usable_budget():
    manager = ResourceManager(ResourceBudget(limit_bytes=1000, headroom_bytes=100))

    result = manager.reserve("load-a", 600)

    assert result.decision is AdmissionDecision.ADMIT
    assert manager.snapshot()[0].state is ReservationState.RESERVED


def test_reservation_rejects_over_budget_without_mutating_ledger():
    manager = ResourceManager(ResourceBudget(limit_bytes=1000, headroom_bytes=100))
    manager.reserve("load-a", 600)

    result = manager.reserve("load-b", 400)

    assert result.decision is AdmissionDecision.REJECT
    assert [item.reservation_id for item in manager.snapshot()] == ["load-a"]


def test_unbounded_budget_returns_unknown_and_does_not_pretend_admission():
    manager = ResourceManager(ResourceBudget(limit_bytes=None))

    result = manager.reserve("load-a", 600)

    assert result.decision is AdmissionDecision.UNKNOWN
    assert manager.snapshot() == ()


def test_commit_can_reconcile_observed_footprint():
    manager = ResourceManager(ResourceBudget(limit_bytes=2000, headroom_bytes=0))
    manager.reserve("load-a", 500)

    result = manager.commit("load-a", observed_bytes=750)

    assert result.decision is AdmissionDecision.ADMIT
    reservation = manager.snapshot()[0]
    assert reservation.state is ReservationState.COMMITTED
    assert reservation.accounted_bytes == 750


def test_observed_overcommit_is_rejected_without_corrupting_reservation():
    manager = ResourceManager(ResourceBudget(limit_bytes=1000))
    manager.reserve("a", 400)
    manager.commit("a")
    manager.reserve("b", 400)

    result = manager.commit("b", observed_bytes=700)

    assert result.decision is AdmissionDecision.REJECT
    b = next(item for item in manager.snapshot() if item.reservation_id == "b")
    assert b.state is ReservationState.RESERVED
    assert b.accounted_bytes == 400


def test_release_and_rollback_are_idempotent():
    manager = ResourceManager(ResourceBudget(limit_bytes=1000))
    manager.reserve("load-a", 100)

    assert manager.release("load-a") is True
    assert manager.release("load-a") is False
    assert manager.rollback("missing") is False


def test_duplicate_reservation_is_rejected():
    manager = ResourceManager(ResourceBudget(limit_bytes=1000))
    manager.reserve("load-a", 100)

    with pytest.raises(ValueError, match="reservation already exists"):
        manager.reserve("load-a", 100)


def test_preview_uses_exact_budget_policy_without_reserving():
    manager = ResourceManager(ResourceBudget(limit_bytes=1000, headroom_bytes=100))
    manager.reserve("existing", 600)
    before = manager.snapshot()
    preview = manager.preview_reservation(400)
    assert preview.decision is AdmissionDecision.REJECT
    assert preview.reason == manager.reserve("new", 400).reason
    assert manager.snapshot() == before
    assert manager.preview_reservation(300).decision is AdmissionDecision.ADMIT
    assert manager.snapshot() == before


def test_preview_without_configured_budget_does_not_invent_admission():
    manager = ResourceManager(ResourceBudget(limit_bytes=None))
    preview = manager.preview_reservation(100)
    assert preview.decision is AdmissionDecision.UNKNOWN
    assert manager.snapshot() == ()
    with pytest.raises(ValueError, match="requested_bytes"):
        manager.preview_reservation(-1)



def _window(*, available_mib=8192, native=1, swap_mib=4096, compressor_step=0, swapout_step=0):
    from local_llm_server.resources import NativeMemoryEvidence, ResourceValue, ResourceValueSource, SystemResourceSnapshot
    mib = 1024**2
    def measured(value, unit="bytes"):
        return ResourceValue(value, ResourceValueSource.MEASURED, unit)
    return [SystemResourceSnapshot(
        captured_at_monotonic=10.0+i, platform="darwin",
        total_memory_bytes=measured(32*1024*mib), available_memory_bytes=measured(available_mib*mib),
        swap_used_bytes=measured(swap_mib*mib),
        native_memory=NativeMemoryEvidence(
            pressure_level=measured(native, "level"), compressor_physical_bytes=measured(4096*mib+i*compressor_step),
            compressor_logical_bytes=measured(8192*mib), pageouts_bytes=measured(100*mib),
            swapouts_bytes=measured(200*mib+i*swapout_step)),
    ) for i in range(3)]


def test_shadow_window_uses_existing_ledger_without_mutation():
    from types import SimpleNamespace
    mib = 1024**2
    samples = _window()
    manager = ResourceManager(ResourceBudget(220*mib), host_observer=SimpleNamespace(snapshot=lambda: samples[-1]))
    assert manager.reserve("pending", 100*mib).decision is AdmissionDecision.ADMIT
    before = manager.snapshot()
    result = manager.preview_memory_window(samples, candidate_bytes=(64*mib,128*mib,256*mib))
    assert result["recommended_probe_bytes"] == 64*mib
    assert result["assessment"] == "eligible_for_existing_bounded_probe"
    assert result["load_authorized"] is False
    assert result["admission_discount_allowed"] is False
    assert result["deltas"]["swap_used_bytes"] == 0
    assert manager.snapshot() == before


@pytest.mark.parametrize("kwargs,expected", [
    ({"native": 2}, "native_pressure_warning_or_critical"),
    ({"available_mib": 6144}, "derived_pressure_gate"),
    ({"swapout_step": 16384}, "paging_or_swap_growth_observed"),
    ({"compressor_step": 16384}, "compressor_growth_observed"),
])
def test_shadow_window_refuses_or_defers_on_pressure_and_paging(kwargs,expected):
    from types import SimpleNamespace
    samples = _window(**kwargs)
    manager = ResourceManager(ResourceBudget(None), host_observer=SimpleNamespace(snapshot=lambda: samples[-1]))
    result = manager.preview_memory_window(samples, candidate_bytes=(64*1024**2,))
    assert result["reason"] == expected
    assert result["recommended_probe_bytes"] is None
    assert not manager.snapshot()


def test_shadow_native_warning_does_not_change_production_policy():
    from types import SimpleNamespace
    sample = _window(native=2)[0]
    manager = ResourceManager(ResourceBudget(None), host_observer=SimpleNamespace(snapshot=lambda: sample))
    assert manager.preview_reservation(64*1024**2).decision is AdmissionDecision.ADMIT
    assert manager.preview_memory_window(_window(native=2), candidate_bytes=(64*1024**2,))["assessment"] == "blocked"


def test_shadow_window_missing_and_reset_evidence_never_qualifies():
    from dataclasses import replace
    from types import SimpleNamespace
    from local_llm_server.resources import ResourceValue
    samples = _window()
    manager = ResourceManager(ResourceBudget(None), host_observer=SimpleNamespace(snapshot=lambda: samples[-1]))
    samples[1] = replace(samples[1], native_memory=replace(samples[1].native_memory,
                         swapouts_bytes=ResourceValue.unavailable("bytes")))
    assert manager.preview_memory_window(samples, candidate_bytes=(64*1024**2,))["assessment"] == "inconclusive"
    assert manager.preview_memory_window(_window(swapout_step=-16384),
                                         candidate_bytes=(64*1024**2,))["reason"] == "counter_reset"


def test_shadow_rejects_invalid_candidate_sizes():
    from types import SimpleNamespace
    samples = _window()
    manager = ResourceManager(ResourceBudget(None), host_observer=SimpleNamespace(snapshot=lambda: samples[-1]))
    for sizes in ((), (True, 1), (64*1024**2, 257*1024**2)):
        with pytest.raises(ValueError, match="invalid bounded probe"):
            manager.preview_memory_window(samples, candidate_bytes=sizes)
