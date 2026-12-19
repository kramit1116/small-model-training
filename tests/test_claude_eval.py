"""The Claude comparison runs against a fake transport: prompt, cost guard, stop at the limit, scoring."""

import json
from pathlib import Path
from typing import Any

import pytest

from smt import claude_eval


def make_files(tmp: Path, n: int = 4) -> tuple[Path, Path]:
    from dataclasses import asdict

    from invoice_audit.synth.dataset import PLANS, Plan

    from smt.data import build_records

    plan = Plan("test", n, seed=33, scan_share=0.0, layouts=PLANS["test"].layouts)
    recs = list(build_records(plan, tmp / "w"))
    train = list(build_records(Plan("train", 3, seed=11, scan_share=0.0), tmp / "t"))
    (tmp / "test.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in recs))
    (tmp / "train.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in train))
    return tmp / "test.jsonl", tmp / "train.jsonl"


class Fake:
    """Answers with the right answer for each record and counts the calls."""

    def __init__(self, records: Path, tokens_in: int = 1000) -> None:
        self.tokens_in = tokens_in
        self.answers = {json.loads(x)["prompt"]: json.loads(x)["answer"] for x in records.read_text().splitlines()}
        self.calls: list[dict[str, Any]] = []

    def __call__(self, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(body)
        text = self.answers[body["messages"][-1]["content"]]
        return {
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": self.tokens_in, "output_tokens": 300},
        }


def test_request_has_schema_prompt_and_examples_and_scores_perfect(tmp_path: Path) -> None:
    test, train = make_files(tmp_path)
    fake = Fake(test)
    usage = claude_eval.run(test, train, tmp_path / "o", "m", 2, 5.0, 3.0, 15.0, fake)
    assert len(fake.calls) == 4 and fake.calls[0]["model"] == "m" and "temperature" not in fake.calls[0]
    assert "CGST, SGST or IGST" in fake.calls[0]["system"]  # same system prompt as the few-shot base model
    assert [m["role"] for m in fake.calls[0]["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    score = json.loads((tmp_path / "o" / "score_test.json").read_text())
    assert score["summary"]["fully_correct"] == 4  # the fake returns the reference answers
    assert usage["invoices_answered"] == 4 and usage["spent_usd"] == pytest.approx(4 * (1000 * 3 + 300 * 15) / 1e6)


def test_refuses_to_start_when_the_estimate_is_above_the_limit(tmp_path: Path) -> None:
    test, train = make_files(tmp_path)
    fake = Fake(test)
    with pytest.raises(SystemExit, match="nothing was sent"):
        claude_eval.run(test, train, tmp_path / "o", "m", 2, 0.0001, 3.0, 15.0, fake)
    assert fake.calls == []


def test_stops_when_the_counted_spend_reaches_the_limit(tmp_path: Path) -> None:
    test, train = make_files(tmp_path)
    fake = Fake(test, tokens_in=1_000_000)  # the API counts far more tokens than the estimate expected
    one = (1_000_000 * 3 + 300 * 15) / 1e6
    usage = claude_eval.run(test, train, tmp_path / "o", "m", 0, one * 1.5, 3.0, 15.0, fake, max_out=10)
    assert len(fake.calls) == 2 and usage["stopped_at_limit"] is True and usage["invoices_answered"] == 2
    scored = json.loads((tmp_path / "o" / "score_test.json").read_text())
    assert len(scored["per_invoice"]) == 2  # only the answered invoices are scored, and usage.json says it is partial
