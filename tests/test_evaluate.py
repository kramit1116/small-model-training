import json
from pathlib import Path

import pytest
from invoice_audit.synth.dataset import Plan

from smt import data, evaluate


@pytest.fixture(scope="module")
def recs(tmp_path_factory: pytest.TempPathFactory) -> list[data.Record]:
    return list(data.build_records(Plan("train", 6, seed=9, scan_share=0.0), tmp_path_factory.mktemp("w")))


def test_gold_answers_score_as_fully_correct_and_valid(recs: list[data.Record]) -> None:
    res = evaluate.score_all(recs, {r.id: r.answer for r in recs})
    s = evaluate.summarise(res)
    assert s.fully_correct == len(recs) and s.valid_output_rate == 1.0
    assert all(v == 1.0 for v in s.field_accuracy.values()) and s.line_f1 == 1.0


def test_missing_and_garbage_answers_are_invalid_and_wrong(recs: list[data.Record]) -> None:
    res = evaluate.score_all(recs, {recs[0].id: "not json"})
    s = evaluate.summarise(res)
    assert s.valid_output_rate == 0.0 and s.fully_correct == 0 and s.line_recall == 0.0


def test_a_changed_value_is_one_wrong_field_and_the_rest_stay_right(recs: list[data.Record]) -> None:
    r = recs[0]
    a = json.loads(r.answer)
    a["grand_total"] = "1.00"
    res = evaluate.score_one(r, json.dumps(a))
    assert res.valid and not res.fully_correct
    assert res.fields["grand_total"] is False
    assert sum(not v for v in res.fields.values()) == 1


def test_a_value_not_printed_on_the_page_is_not_trusted(recs: list[data.Record]) -> None:
    r = recs[0]
    a = json.loads(r.answer)
    a["invoice_number"] = "ZZZ-NOT-ON-PAGE-1"
    assert evaluate.score_one(r, json.dumps(a)).fields["invoice_number"] is False


def test_lines_from_prompt_keep_columns_and_text(recs: list[data.Record]) -> None:
    lines = evaluate.lines_from_prompt(recs[0].prompt, False)
    assert "\n".join(line.text for line in lines) == recs[0].prompt.removeprefix("<document>\n").removesuffix(
        "\n</document>"
    )


def test_paired_bootstrap_interval_contains_the_mean_and_detects_a_clear_gap() -> None:
    a, b = [1.0] * 40, [0.0] * 40
    r = evaluate.paired_bootstrap(a, b, draws=500)
    assert r["mean_difference"] == 1.0 and r["ci95_low"] == 1.0
    noisy = evaluate.paired_bootstrap([0.9, 0.1, 0.8, 0.2] * 10, [0.2, 0.9, 0.1, 0.8] * 10, draws=500)
    assert noisy["ci95_low"] <= noisy["mean_difference"] <= noisy["ci95_high"]
    with pytest.raises(ValueError):
        evaluate.paired_bootstrap([1.0], [1.0, 2.0])


def test_load_answers(tmp_path: Path) -> None:
    p = tmp_path / "a.jsonl"
    p.write_text('{"id":"x","answer":"{}"}\n\n{"id":"y","answer":"[]"}\n')
    assert evaluate.load_answers(str(p)) == {"x": "{}", "y": "[]"}
