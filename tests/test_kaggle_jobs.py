"""The prepared Kaggle jobs point at real configs and use only options kaggle/run/run.py handles."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_check_job_is_runnable_by_run_py() -> None:
    job = json.loads((ROOT / "kaggle/run/job-check.json").read_text())
    assert (ROOT / job["config"]).exists() and yaml.safe_load((ROOT / job["config"]).read_text())["kind"] == "sft"
    run_py = (ROOT / "kaggle/run/run.py").read_text()
    for check in job["checks"]:
        assert f'"{check}" in (JOB.get("checks")' in run_py
    assert job["splits"] == ["test"]
