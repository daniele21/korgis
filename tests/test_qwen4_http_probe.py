import json
import sys
from unittest.mock import MagicMock

import pytest

from local_llm_server import cli, qwen4_http_probe as http_probe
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
@pytest.mark.parametrize("model_alias", [_ALIAS, http_probe.QWEN4_REGISTRY_KEY])
def test_completion_requires_exact_answer_and_normal_stop(answer, stop, accepted, model_alias):
    payload = {"model": model_alias, "choices": [{"message": {"content": json.dumps(answer)},
                                            "finish_reason": stop}],
               "usage": {"prompt_tokens": 23, "completion_tokens": 6}}
    if accepted:
        assert validate_response(payload, model_alias=model_alias)["output_contract_passed"] is True
    else:
        with pytest.raises(ValueError, match="guarded_http_invalid_completion"):
            validate_response(payload, model_alias=model_alias)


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


@pytest.mark.parametrize("reason", ["compressor_growth_observed", "paging_or_swap_growth_observed"])
def test_quiet_wait_retries_only_before_worker_start(tmp_path, monkeypatch, reason):
    transient = {"reason": "guarded_http_host_preflight_refused", "observation": None,
                 "shadow_preflight": {"reason": reason}}
    observed = {"reason": "diagnostic_only", "observation": {}}
    calls = iter((transient, observed))
    monkeypatch.setattr(http_probe, "probe", lambda *args, **kwargs: next(calls))
    monkeypatch.setattr(http_probe.time, "sleep", lambda _: None)
    assert http_probe.probe_with_quiet_wait(
        tmp_path, tmp_path / "model", source="a", tree="b", trial=None, wait_seconds=40,
    ) == observed


def test_quiet_wait_does_not_retry_hard_pressure_refusal(tmp_path, monkeypatch):
    blocked = {"reason": "guarded_http_host_preflight_refused", "observation": None,
               "shadow_preflight": {"reason": "derived_pressure_gate"}}
    calls = iter((blocked,))
    monkeypatch.setattr(http_probe, "probe", lambda *args, **kwargs: next(calls))
    assert http_probe.probe_with_quiet_wait(
        tmp_path, tmp_path / "model", source="a", tree="b", trial=None, wait_seconds=40,
    ) == blocked


def test_serve_dispatches_supervised_session_only_when_selected(monkeypatch, tmp_path):
    product = MagicMock()
    supervised = MagicMock(return_value=0)
    monkeypatch.setattr(cli, "_cmd_serve", product)
    monkeypatch.setattr(cli, "_cmd_qwen4_serve", supervised)
    model_args = ["local-llm", "serve", "--model", http_probe.QWEN4_REGISTRY_KEY]
    monkeypatch.setattr(sys, "argv", model_args)
    cli.main()
    product.assert_called_once()
    supervised.assert_not_called()

    monkeypatch.setattr(sys, "argv", [*model_args, "--qwen4-supervised-candidate", str(tmp_path),
                                     "--qwen4-build", "commit", "tree", "--port", "1236"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    product.assert_called_once()
    supervised.assert_called_once()
    args = supervised.call_args.args[0]
    assert args.qwen4_supervised_candidate == tmp_path
    assert args.qwen4_build == ["commit", "tree"]
    assert args.port == 1236


def test_supervised_serve_rejects_admin_flag_before_launch(monkeypatch, tmp_path, capsys):
    supervised = MagicMock()
    monkeypatch.setattr(cli, "_cmd_qwen4_serve", supervised)
    monkeypatch.setattr(sys, "argv", [
        "local-llm", "serve", "--model", http_probe.QWEN4_REGISTRY_KEY,
        "--qwen4-supervised-candidate", str(tmp_path), "--qwen4-build", "commit", "tree",
        "--enable-admin-api",
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "unsupported with --qwen4-supervised-candidate: --enable-admin-api" in capsys.readouterr().err
    supervised.assert_not_called()
