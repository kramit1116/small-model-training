"""The DPO finite-gradient guard needs no torch."""

import pytest

from smt.train_dpo import assert_finite


def test_nan_gradients_stop_the_run():
    assert_finite([{"step": 1, "grad_norm": 0.7}, {"step": 2}])
    with pytest.raises(SystemExit, match="not finite at steps \\[2\\]"):
        assert_finite([{"step": 1, "grad_norm": 0.7}, {"step": 2, "grad_norm": float("nan")}])


def _cfg(**dpo: object):
    from smt.config import RunCfg

    return RunCfg.model_validate(
        {
            "name": "dpo-guard",
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "base_revision": "a1b2c3d4e5f6",
            "kind": "sft+dpo",
            "dpo": {"beta": 0.1, **dpo},
        }
    )


def test_dpo_directory_refuses_changed_settings_or_pairs(tmp_path):
    from smt.rundir import ConfigChanged
    from smt.train_dpo import dpo_digest, guard_dpo_dir

    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text('{"a": 1}\n')
    out = tmp_path / "dpo"
    first = dpo_digest(_cfg(), pairs)
    guard_dpo_dir(out, first)
    guard_dpo_dir(out, dpo_digest(_cfg(), pairs))  # same settings and pairs: resume is allowed
    with pytest.raises(ConfigChanged):
        guard_dpo_dir(out, dpo_digest(_cfg(beta=0.2), pairs))
    pairs.write_text('{"a": 2}\n')
    with pytest.raises(ConfigChanged):
        guard_dpo_dir(out, dpo_digest(_cfg(), pairs))


def test_final_speed_takes_the_trainers_closing_entry():
    from smt.train_sft import final_speed

    hist = [{"step": 1, "loss": 1.0}, {"step": 2, "train_runtime": 12.5, "train_samples_per_second": 3.0}]
    assert final_speed(hist) == [hist[1]]
    assert final_speed(hist[:1]) == []
