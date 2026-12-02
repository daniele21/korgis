from unittest.mock import Mock

from local_llm_server.video_benchmark import BenchmarkLab, BenchmarkRequest


def test_suite_runs_sequentially_and_keeps_reference_seed(tmp_path):
    lab = BenchmarkLab(tmp_path)
    source_id = "a" * 32
    suite = lab.create(BenchmarkRequest(source_job_id=source_id, cases=[
        {"label": "8 GiB", "budget_gib": 8},
        {"label": "12 GiB", "budget_gib": 12, "spatial_tiling": False},
    ]))
    jobs = {source_id: {"request": {"prompt": "same", "seed": 42, "preview": True}}}
    control = Mock()
    control.snapshot.return_value = {"owned": True, "status": "listening"}
    submitted = []

    def submit(payload):
        submitted.append(payload)
        key = str(len(submitted)) * 32
        jobs[key] = {"id": key, "status": "generating"}
        return jobs[key]

    def tick():
        lab.tick(control=control, get_job=jobs.__getitem__, submit=submit,
                 request_cancel=Mock(), validate_ready=Mock())

    tick()
    assert suite["status"] == "starting"
    tick()
    assert suite["status"] == "running"
    tick()
    assert len(submitted) == 1
    jobs[suite["cases"][0]["job_id"]]["status"] = "completed"
    tick()
    assert suite["status"] == "pending"
    control.close.assert_called_once()
    tick()
    tick()
    assert submitted[1]["seed"] == 42
    assert submitted[1]["prompt"] == "same"
    assert submitted[1]["preview"] is False
    assert submitted[1]["spatial_tiling"] is False
    jobs[suite["cases"][1]["job_id"]]["status"] = "completed"
    tick()
    assert suite["status"] == "completed"
    assert not lab.busy
    assert lab.history()[0]["status"] == "completed"


def test_failed_suite_does_not_start_next_trial(tmp_path):
    lab = BenchmarkLab(tmp_path)
    suite = lab.create(BenchmarkRequest(source_job_id="a"*32, cases=[
        {"label": "A", "budget_gib": 8}, {"label": "B", "budget_gib": 12}]))
    control = Mock()
    control.start.side_effect = ValueError("insufficient memory")
    lab.tick(control=control, get_job=Mock(), submit=Mock(), request_cancel=Mock(), validate_ready=Mock())
    assert suite["status"] == "failed"
    assert suite["cases"][1]["status"] == "pending"
    control.start.assert_called_once()


def test_recovery_does_not_automatically_resume(tmp_path):
    lab = BenchmarkLab(tmp_path)
    lab.create(BenchmarkRequest(source_job_id="a"*32, cases=[{"label": "A", "budget_gib": 8}]))
    restarted = BenchmarkLab(tmp_path)
    restarted.recover()
    assert restarted.history()[0]["status"] == "interrupted"
    assert not restarted.busy
