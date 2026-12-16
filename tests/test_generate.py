import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.test_train_sft import make_data  # noqa: E402

from smt.generate import run  # noqa: E402


def test_tiny_generation_writes_one_answer_per_record(tmp_path):
    data = make_data(tmp_path / "d", n=6)
    out = tmp_path / "answers.jsonl"
    stats = run(data / "train.jsonl", out, "", None, None, batch=4, max_new=5, tiny=True)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"r{i}" for i in range(6)]  # file order, not the length order used for batching
    assert stats["invoices"] == 6 and all(isinstance(r["answer"], str) for r in rows)


def test_tiny_sampling_gives_k_answers_per_record(tmp_path):
    from smt.generate import run_samples

    data = make_data(tmp_path / "d", n=4)
    out = tmp_path / "samples.jsonl"
    stats = run_samples(data / "train.jsonl", out, "", None, [], 3, 1.0, batch=2, max_new=5, tiny=True)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"r{i}" for i in range(4)]
    assert all(len(r["answers"]) == 3 for r in rows) and stats["samples_each"] == 3
