import json
from pathlib import Path

import pytest

from smt.config import RunCfg
from smt.rundir import ConfigChanged, latest_checkpoint, prepare


def cfg(tmp: Path, **over: object) -> RunCfg:
    base = {"name": "r1", "base_model": "m/x", "base_revision": "abcdef1", "output_dir": str(tmp)}
    return RunCfg.model_validate({**base, **over})


def test_first_start_writes_config_and_manifest(tmp_path: Path) -> None:
    d, ckpt = prepare(cfg(tmp_path), "deadbee", "h1")
    assert ckpt is None and (d / "config.yaml").exists()
    m = json.loads((d / "manifest.json").read_text())
    assert m["git_commit"] == "deadbee" and m["data_hash"] == "h1"


def test_restart_with_same_config_resumes_from_the_newest_finished_checkpoint(tmp_path: Path) -> None:
    d, _ = prepare(cfg(tmp_path), "c", "h1")
    for step, done in ((100, True), (200, True), (300, False)):  # 300 was cut off before it finished
        (d / f"checkpoint-{step}").mkdir()
        if done:
            (d / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    _, ckpt = prepare(cfg(tmp_path), "c", "h1")
    assert ckpt is not None and ckpt.name == "checkpoint-200"


def test_changed_config_or_data_is_refused(tmp_path: Path) -> None:
    prepare(cfg(tmp_path), "c", "h1")
    with pytest.raises(ConfigChanged, match="config"):
        prepare(cfg(tmp_path, lora={"rank": 64}), "c", "h1")
    with pytest.raises(ConfigChanged, match="data"):
        prepare(cfg(tmp_path), "c", "h2")


def test_no_checkpoints_means_start_from_scratch(tmp_path: Path) -> None:
    assert latest_checkpoint(tmp_path) is None
