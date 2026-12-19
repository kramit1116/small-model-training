"""M2 check: our rules baseline reproduces the agent's own rules result on its digital test invoices."""

import json
from pathlib import Path

import pytest
from invoice_audit.synth.dataset import PLANS

from smt import baselines, data, evaluate, score

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def test_digital(tmp_path_factory: pytest.TempPathFactory) -> list[data.Record]:
    recs = data.build_records(PLANS["test"], tmp_path_factory.mktemp("w"))
    return [r for r in recs if not r.scanned]  # the reference file is digital-only; scans need Tesseract


@pytest.mark.slow
def test_rules_baseline_equals_the_agents_digital_test_result(test_digital: list[data.Record]) -> None:
    ref = json.loads((HERE / "vendor/invoice_audit/test-rules-digital.json").read_text())["digital"]
    assert len(test_digital) == ref["invoices"] == 95
    s = evaluate.summarise(evaluate.score_all(test_digital, baselines.rules_answers(test_digital)))
    assert s.fully_correct == ref["fully_correct_invoices"] == 0
    for name, want in ref["fields"].items():
        assert s.field_accuracy.get(name, 0.0) == pytest.approx(want["accuracy"], abs=1e-4), name
    assert s.line_f1 == ref["line_items"]["f1"]


@pytest.mark.slow
def test_score_run_writes_paired_difference_against_a_baseline(test_digital: list[data.Record], tmp_path: Path) -> None:
    recs = test_digital[:12]
    rules = score.run(recs, baselines.rules_answers(recs), "rules")
    (tmp_path / "rules.json").write_text(json.dumps(rules))
    gold = score.run(recs, {r.id: r.answer for r in recs}, "gold", tmp_path / "rules.json")
    diff = gold["vs_baseline"]["fully_correct_difference"]  # type: ignore[index]
    assert diff["mean_difference"] == 1.0 and diff["ci95_low"] == 1.0
    with pytest.raises(ValueError):
        score.run(recs[:5], {}, "x", tmp_path / "rules.json")
