import json
from unittest.mock import MagicMock

import pytest

from local_llm_server.qwen4_http_probe import _ALIAS, HTTPSession, HTTPTrial, validate_response


def test_http_trial_binds_loopback_with_fixed_profile_and_private_key(tmp_path, monkeypatch):
    reservation = MagicMock()
    reservation.__enter__.return_value = reservation
    reservation.getsockname.return_value = ("127.0.0.1", 12345)
    monkeypatch.setattr("local_llm_server.qwen4_http_probe.socket.socket", lambda: reservation)
    trial = HTTPTrial()
    env = {}
    argv = trial.command(tmp_path / "server", tmp_path / "model", str(tmp_path), env)
    reservation.bind.assert_called_once_with(("127.0.0.1", 0))
    assert argv[argv.index("--host")+1] == "127.0.0.1"
    assert argv[argv.index("--parallel")+1] == "1"
    assert argv[argv.index("--moe-cache-mib")+1] == "1024"
    assert trial.key not in argv
    assert (tmp_path / "key").stat().st_mode & 0o777 == 0o600
    assert env["KORGIS_QWEN_IO_WORKERS"] == "2"


@pytest.mark.parametrize("answer,stop,accepted", [
    ({"day": "Tuesday"}, "stop", True),
    ({"day": "Monday"}, "stop", False),
    ({"day": "Tuesday"}, "length", False),
])
def test_completion_requires_exact_answer_and_normal_stop(answer, stop, accepted):
    payload = {"model": _ALIAS, "choices": [{"message": {"content": json.dumps(answer)},
                                            "finish_reason": stop}],
               "usage": {"prompt_tokens": 23, "completion_tokens": 6}}
    if accepted:
        assert validate_response(payload)["output_contract_passed"] is True
    else:
        with pytest.raises(ValueError, match="guarded_http_invalid_completion"):
            validate_response(payload)


def test_session_publishes_private_curl_config_and_removes_it(tmp_path, monkeypatch, capsys):
    config = tmp_path / "curl.conf"
    trial = HTTPSession(port=1236, duration=60, curl_config=config)
    trial.port = 1236

    def wait(seconds):
        assert seconds == 60
        assert trial.ready.is_set()
        assert config.stat().st_mode & 0o777 == 0o600
        assert config.read_text() == f'header = "Authorization: Bearer {trial.key}"\n'
        return True

    monkeypatch.setattr(trial.stop_requested, "wait", wait)
    monkeypatch.setattr(HTTPTrial, "closed", lambda _: True)
    assert trial.exercise() == {"session_ready": True, "stop": "operator_stop"}
    assert trial.key not in capsys.readouterr().err
    assert trial.closed()
    assert not config.exists()


def test_session_does_not_replace_an_existing_curl_config(tmp_path, monkeypatch):
    config = tmp_path / "curl.conf"
    config.write_text("existing")
    trial = HTTPSession(port=1236, duration=60, curl_config=config)
    monkeypatch.setattr(HTTPTrial, "closed", lambda _: True)
    with pytest.raises(FileExistsError):
        trial.exercise()
    assert trial.closed()
    assert config.read_text() == "existing"


def test_stop_before_readiness_prevents_session(tmp_path):
    trial = HTTPSession(port=1236, duration=60, curl_config=tmp_path / "curl.conf")
    trial.request_stop()
    assert trial.cancelled_before_ready()
    with pytest.raises(ValueError, match="guarded_http_session_cancelled"):
        trial.exercise()
