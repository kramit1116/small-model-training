from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from smt.config import DataCfg, LoraCfg, RunCfg, load_config

BASE = {
    "name": "sft-r16-n2000-s1",
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "base_revision": "a1b2c3d4e5f6",
}


def make(**over: object) -> RunCfg:
    return RunCfg.model_validate({**BASE, **over})


def test_defaults_validate_and_hash_is_stable() -> None:
    a, b = make(), make()
    assert a.digest() == b.digest() and len(a.digest()) == 16


def test_any_setting_that_changes_the_run_changes_the_hash() -> None:
    base = make().digest()
    assert make(lora={"rank": 64}).digest() != base
    assert make(data={"train_size": 1000}).digest() != base
    assert make(sft={"seed": 2}).digest() != base


def test_dev_layout_cannot_be_a_training_layout() -> None:
    with pytest.raises(ValidationError, match="must not be a training layout"):
        DataCfg(train_layouts=("ledger", "banner"), dev_layout="banner")


def test_unknown_keys_are_rejected_so_typos_do_not_pass_silently() -> None:
    with pytest.raises(ValidationError):
        make(lora={"rnak": 8})


def test_dpo_section_matches_kind() -> None:
    with pytest.raises(ValidationError, match="needs a dpo section"):
        make(kind="sft+dpo")
    with pytest.raises(ValidationError, match="only valid"):
        make(kind="sft", dpo={"beta": 0.1})
    assert make(kind="sft+dpo", dpo={"beta": 0.1}).dpo is not None


def test_alpha_defaults_to_twice_the_rank() -> None:
    assert LoraCfg(rank=8).effective_alpha == 16 and LoraCfg(rank=8, alpha=8).effective_alpha == 8


def test_name_must_be_safe_for_a_directory() -> None:
    with pytest.raises(ValidationError):
        make(name="../escape")


def test_revision_must_be_pinned() -> None:
    with pytest.raises(ValidationError):
        make(base_revision="main")


def test_load_config_reads_yaml_and_rejects_non_mappings(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(BASE))
    assert load_config(p).name == BASE["name"]
    p.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(p)


def test_every_shipped_config_validates() -> None:
    files = sorted(Path(__file__).resolve().parents[1].glob("configs/*.yaml"))
    assert files, "no configs shipped"
    for f in files:
        load_config(f)
