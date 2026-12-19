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


def test_schema_prompt_changes_the_system_prompt_only(tmp_path, monkeypatch):
    import smt.generate as g

    seen = []
    real = g.answer_batch

    def spy(model, tok, prompts, max_new):
        seen.append(prompts[0])
        return real(model, tok, prompts, max_new)

    monkeypatch.setattr(g, "answer_batch", spy)
    data = make_data(tmp_path / "d", n=2)
    run(data / "train.jsonl", tmp_path / "a.jsonl", "", None, None, batch=2, max_new=3, tiny=True)
    run(data / "train.jsonl", tmp_path / "b.jsonl", "", None, None, batch=2, max_new=3, tiny=True, schema_prompt=True)
    plain, schema = seen
    assert "CGST, SGST or IGST" not in plain[0]["content"] and "CGST, SGST or IGST" in schema[0]["content"]
    assert plain[1:] == schema[1:] and len(plain) == 2  # same user message, no examples added
