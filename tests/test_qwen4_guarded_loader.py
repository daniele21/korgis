from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from local_llm_server import qwen4_guarded_loader as loader
from local_llm_server.resource_manager import AdmissionDecision


def phase(name, model=0, context=0, compute=0):
    return {"event":name,"model_bytes":model,"context_bytes":context,
            "compute_bytes":compute,"footprint_bytes":1024}


def request(size=128*loader._MIB):
    return {"event":"request","id":1,"kind":"mapping","bytes":size}


def complete(size=128*loader._MIB):
    return {"event":"allocated","id":1,"bytes":size,"footprint_bytes":size+1024}


def manager():
    m = Mock()
    m.reserve.return_value = m.commit.return_value = SimpleNamespace(decision=AdmissionDecision.ADMIT)
    return m


def test_actual_loader_grants_and_phase_release():
    channel, m = Mock(), manager()
    channel.receive.side_effect = [request(),complete(),
        phase("model_loaded",128*loader._MIB),
        phase("context_ready",128*loader._MIB,32*loader._MIB,loader._MIB),phase("released")]
    report = {"stages":[]}
    loader.run_load_protocol(channel,m,report=report,observe=lambda:{},permit=Mock(),
                             settle=lambda observe:{"stable":True,"samples":[]})
    assert channel.send.call_args_list[-1].args == ("continue released",)
    assert report["model_loaded"]["model_bytes"] == 128*loader._MIB
    assert report["context_ready"]["context_bytes"] == 32*loader._MIB
    assert report["released"]["model_bytes"] == 0
    assert len(report["stages"]) == 1
    assert m.commit.call_count == 2


def test_native_request_refusal_never_grants():
    channel, m = Mock(), manager()
    channel.receive.return_value = request()
    m.reserve.return_value = SimpleNamespace(decision=AdmissionDecision.REJECT,reason="refused")
    report = {"stages":[]}
    with pytest.raises(ValueError,match="guarded_loader_reservation_refused"):
        loader.run_load_protocol(channel,m,report=report,observe=lambda:{},permit=Mock(),
                                 settle=lambda observe:{"stable":True,"samples":[]})
    channel.send.assert_called_once_with("begin")
    assert report["admission_refusal"] == "refused"


def test_invalid_size_and_phase_fail_closed():
    channel,m = Mock(),manager()
    channel.receive.return_value = request(loader._SINGLE+1)
    with pytest.raises(ValueError,match="guarded_loader_request_invalid"):
        loader.run_load_protocol(channel,m,report={"stages":[]},observe=lambda:{},permit=Mock(),
                                 settle=lambda observe:{"stable":True,"samples":[]})
    m.reserve.assert_not_called()
    with pytest.raises(ValueError):
        loader._checkpoint(phase("context_ready",1,0,1),"context_ready",loader._TOTAL)


def test_failed_settling_prevents_next_native_allocation():
    channel,m = Mock(),manager()
    channel.receive.side_effect = [request(),complete()]
    settle = Mock(side_effect=[{"stable":True,"samples":[]},{"stable":False,"samples":[]}])
    with pytest.raises(ValueError,match="guarded_loader_not_stable"):
        loader.run_load_protocol(channel,m,report={"stages":[]},observe=lambda:{},permit=Mock(),settle=settle)
    assert channel.send.call_args_list[-1].args == ("admit 1",)


@pytest.mark.parametrize("configured,expected", [(None, True), (True, True), (False, False)])
def test_actual_loader_respects_macos_default_guard(monkeypatch, tmp_path, configured, expected):
    from local_llm_server.resource_policy import ResourcePolicySettings
    monkeypatch.setattr(loader.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(loader.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(loader, "verify_artifact", lambda *args: tmp_path/"binary")
    monkeypatch.setattr(loader, "ArtifactVerificationStore", Mock())
    receipt = SimpleNamespace(sha256=loader._MANIFEST, artifact_path=str(tmp_path/"model.gguf"),
                              matches_file=lambda:True)
    monkeypatch.setattr(loader, "inspect_local_bundle",
                        lambda *args: ({"registry_matches_receipt":True},receipt))
    monkeypatch.setattr(loader.ResourcePolicySettings, "from_environment",
                        lambda:ResourcePolicySettings(host_memory_guard_enabled=configured))
    monkeypatch.setattr(loader, "MacOSResourceObserver", Mock())
    monkeypatch.setattr(loader, "preflight_window", Mock(return_value={}))
    monkeypatch.setattr(loader, "warning_preflight", Mock(return_value={"eligible":True}))
    def execute_checked(binary, path, *, observer, manager, **kwargs):
        assert manager.host_protection_enabled
        assert observer is not None
        return {"status":"observed","reason":"diagnostic_only","model_loaded":{},"context_ready":{}}
    execute = Mock(side_effect=execute_checked)
    monkeypatch.setattr(loader, "execute", execute)
    report = loader.probe(tmp_path,source="a"*40,tree="b"*40,digest="c"*64)
    assert execute.called is expected
    assert (report["status"] == "observed") is expected
    if not expected:
        assert report["reason"] == "live_host_guard_required"


def test_measured_large_mapping_requires_ordinary_ledger_grant():
    size = 1671168000
    channel, m = Mock(), manager()
    channel.receive.side_effect = [request(size),complete(size),
        phase("model_loaded",size),
        phase("context_ready",size,32*loader._MIB,loader._MIB),phase("released")]
    report = {"stages":[]}
    loader.run_load_protocol(channel,m,report=report,observe=lambda:{},permit=Mock(),
                             settle=lambda observe:{"stable":True,"samples":[]})
    assert report["stages"][0]["request"]["bytes"] == size
    assert report["pending_request"] is None
    assert m.reserve.call_args.args == ("native-1",size+loader._PADDING)
    assert loader._SINGLE == 2048*loader._MIB
    assert loader._TOTAL == 5*1024*loader._MIB


def test_large_mapping_refused_when_live_headroom_insufficient():
    from local_llm_server.resources import ResourceBudget, ResourceValue, ResourceValueSource, SystemResourceSnapshot, NativeMemoryEvidence
    from local_llm_server.resource_manager import ReservationKind
    def measured(value, unit="bytes"):
        return ResourceValue(value, ResourceValueSource.MEASURED, unit)
    def ledger(available):
        sample = SystemResourceSnapshot(
            captured_at_monotonic=1,platform="darwin",
            total_memory_bytes=measured(32*1024**3),available_memory_bytes=measured(available),
            native_memory=NativeMemoryEvidence(pressure_level=measured(2,"level")))
        return loader._LoaderLedger(ResourceBudget(None),host_observer=SimpleNamespace(snapshot=lambda:sample))
    size = 1671168000+loader._PADDING
    assert ledger(7*1024**3).reserve("large",size,kind=ReservationKind.TRANSIENT).decision is AdmissionDecision.ADMIT
    assert ledger(6*1024**3).reserve("large",size,kind=ReservationKind.TRANSIENT).decision is AdmissionDecision.REJECT


def test_guarded_loader_retains_cumulative_cap():
    channel,m = Mock(),manager()
    size = loader._SINGLE
    channel.receive.side_effect = [
        request(size),complete(size),
        request(size)|{"id":2},complete(size)|{"id":2},
        request(size)|{"id":3}]
    report = {"stages":[]}
    with pytest.raises(ValueError,match="guarded_loader_request_invalid"):
        loader.run_load_protocol(channel,m,report=report,observe=lambda:{},permit=Mock(),
                                 settle=lambda observe:{"stable":True,"samples":[]})
    assert m.reserve.call_count == 2
    assert len(report["stages"]) == 2


def test_http_request_keeps_late_allocations_under_admission():
    channel, m, trial = Mock(), manager(), Mock()
    channel.receive.side_effect = [
        phase("model_loaded", 128*loader._MIB),
        phase("context_ready", 128*loader._MIB, 32*loader._MIB, loader._MIB),
        request(), complete(), None,
    ]
    trial.result.return_value = {"output_contract_passed": True}
    report = {"stages": []}
    loader.run_load_protocol(channel, m, report=report, observe=lambda: {}, permit=Mock(),
                             settle=lambda observe: {"stable": True}, http_trial=trial)
    trial.start.assert_called_once_with()
    m.reserve.assert_called_once()
    channel.child.terminate.assert_called_once_with()
    assert report["http"]["output_contract_passed"]
