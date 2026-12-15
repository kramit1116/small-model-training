"""The SFT path on CPU with a random tiny model: it trains, leaves the prompt out of the loss, and resumes exactly."""

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")

from smt.config import RunCfg  # noqa: E402
from smt.train_sft import length_report, load_records, tiny_model_and_tokenizer, to_example, train  # noqa: E402
from smt.vendor import ensure  # noqa: E402


def make_data(tmp: Path, n: int = 60) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"r{i}", "split": "train", "layout": "ledger", "scanned": False, "seed": i, "text_hash": str(i),
                "prompt": f"<document>\nInvoice INV-{i:04d} | total {i * 37 % 900}.00\nSupplier {i % 5}\n</document>",
                "answer": json.dumps({"invoice_number": f"INV-{i:04d}", "total": f"{i * 37 % 900}.00"}),
            }
        )  # fmt: skip
    (tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp


def cfg(tmp: Path, name: str) -> RunCfg:
    return RunCfg.model_validate(
        {
            "name": name, "base_model": "tiny/random", "base_revision": "tinyrandom0",
            "data": {"train_size": 50}, "lora": {"rank": 4},
            "sft": {"epochs": 2, "per_device_batch": 2, "grad_accum": 2, "max_seq_len": 1024, "save_every_steps": 10,
                    "fp16": False, "learning_rate": 0.002},
            "output_dir": str(tmp / "runs"),
        }
    )  # fmt: skip


def test_example_keeps_prompt_and_completion_apart():
    ensure()
    from smt.data import SYSTEM

    ex = to_example({"prompt": "P", "answer": "A"}, SYSTEM)
    assert ex["prompt"][-1] == {"role": "user", "content": "P"}
    assert ex["completion"] == [{"role": "assistant", "content": "A"}]


def test_length_report_counts_cut_examples(tmp_path):
    ensure()
    from smt.data import SYSTEM

    rows = load_records(make_data(tmp_path / "d") / "train.jsonl")
    _, tok = tiny_model_and_tokenizer(rows, SYSTEM, 1)
    assert length_report(rows, tok, SYSTEM, 4096)["share_cut"] == 0
    assert length_report(rows, tok, SYSTEM, 10)["share_cut"] == 1


def test_trains_and_resume_gives_the_same_adapter(tmp_path):
    import torch
    from safetensors.torch import load_file

    data = make_data(tmp_path / "d")
    run = train(cfg(tmp_path, "run-a"), data, tiny=True)
    assert (run / "length_report.json").exists() and (run / "adapter").exists()
    full = load_file(run / "adapter" / "adapter_model.safetensors")
    ckpts = sorted(p.name for p in run.glob("checkpoint-*"))
    assert len(ckpts) >= 2
    shutil.rmtree(run / "adapter")
    shutil.rmtree(run / sorted(ckpts, key=lambda s: int(s.split("-")[1]))[-1])
    train(cfg(tmp_path, "run-a"), data, tiny=True)  # same config and data: continues from the older checkpoint
    again = load_file(run / "adapter" / "adapter_model.safetensors")
    assert full.keys() == again.keys()
    for k in full:
        assert torch.allclose(full[k], again[k], atol=1e-6), k
