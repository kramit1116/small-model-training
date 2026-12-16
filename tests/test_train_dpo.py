"""DPO on a random tiny model: it trains from an SFT adapter, the reference is the SFT model, and the result stacks."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")

from tests.test_train_sft import cfg, make_data  # noqa: E402

from smt.config import RunCfg  # noqa: E402
from smt.generate import run  # noqa: E402
from smt.train_dpo import to_pair_example, train_dpo  # noqa: E402
from smt.train_sft import train  # noqa: E402


def dpo_cfg(tmp_path, name: str) -> RunCfg:
    raw = cfg(tmp_path, name).model_dump(mode="json")
    raw["kind"] = "sft+dpo"
    raw["dpo"] = {"beta": 0.1, "learning_rate": 5e-4, "epochs": 1, "max_pairs": 50}
    return RunCfg.model_validate(raw)


def test_pair_example_shares_the_prompt() -> None:
    ex = to_pair_example({"prompt": "P", "chosen": "C", "rejected": "R"}, "S")
    assert ex["prompt"][-1]["content"] == "P"
    assert ex["chosen"] == [{"role": "assistant", "content": "C"}]
    assert ex["rejected"] == [{"role": "assistant", "content": "R"}]


def test_dpo_trains_from_sft_adapter_and_stacks_at_inference(tmp_path):
    from safetensors.torch import load_file

    data = make_data(tmp_path / "d")
    sft = train(cfg(tmp_path, "run-d"), data, tiny=True)
    rows = [json.loads(x) for x in (data / "train.jsonl").read_text().splitlines()][:16]
    pairs = [
        {"id": r["id"], "prompt": r["prompt"], "chosen": r["answer"], "rejected": "garbage", "on_policy": False}
        for r in rows
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    out = train_dpo(dpo_cfg(tmp_path, "run-d"), data, sft / "adapter", pairs_path, tiny=True)
    assert (out / "adapter" / "adapter_model.safetensors").exists()
    curve = json.loads((out / "loss_curve.json").read_text())
    assert curve and "loss" in curve[0]
    weights = load_file(out / "adapter" / "adapter_model.safetensors")
    assert any(v.abs().sum() > 0 for k, v in weights.items() if "lora_B" in k)  # it learned something
    answers = tmp_path / "a.jsonl"
    stats = run(
        data / "train.jsonl",
        answers,
        "",
        None,
        out / "adapter",
        batch=4,
        max_new=5,
        tiny=True,
        limit=4,
        pre_adapter=sft / "adapter",
    )
    assert stats["invoices"] == 4
