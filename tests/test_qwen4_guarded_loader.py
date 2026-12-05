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
