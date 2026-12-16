import json

import pytest
from invoice_audit.synth.dataset import Plan

from smt import data
from smt.pairs import build_pairs


@pytest.fixture(scope="module")
def recs(tmp_path_factory: pytest.TempPathFactory) -> list[data.Record]:
    return list(data.build_records(Plan("train", 5, seed=9, scan_share=0.0), tmp_path_factory.mktemp("w")))


def wrong(rec: data.Record) -> str:
    a = json.loads(rec.answer)
    a["grand_total"] = "1.00"
    return json.dumps(a)


def test_correct_sample_is_chosen_and_wrong_one_rejected(recs: list[data.Record]) -> None:
    r = recs[0]
    pairs, stats = build_pairs([r], {r.id: [wrong(r), r.answer, "garbage"]})
    assert len(pairs) == 1
    p = pairs[0]
    assert p["on_policy"] and p["chosen"] == r.answer
    assert p["rejected"] == "garbage"  # invalid is worse than a valid answer with one wrong field
    assert stats["on_policy_share"] == 1.0 and stats["invalid_rejected_share"] == 1.0


def test_gold_is_chosen_off_policy_when_no_sample_is_correct(recs: list[data.Record]) -> None:
    r = recs[0]
    pairs, stats = build_pairs([r], {r.id: [wrong(r), "garbage"]})
    assert pairs[0]["chosen"] == r.answer and not pairs[0]["on_policy"]
    assert pairs[0]["rejected"] == "garbage"
    assert stats["on_policy_share"] == 0.0


def test_invoices_with_all_correct_or_no_samples_give_no_pair(recs: list[data.Record]) -> None:
    a, b = recs[0], recs[1]
    pairs, stats = build_pairs([a, b], {a.id: [a.answer, a.answer]})
    assert pairs == [] and stats["all_samples_correct"] == 1 and stats["without_samples"] == 1


def test_max_pairs_is_applied_with_a_fixed_seed(recs: list[data.Record]) -> None:
    samples = {r.id: [wrong(r)] for r in recs}
    one, stats = build_pairs(recs, samples, max_pairs=2, seed=3)
    two, _ = build_pairs(recs, samples, max_pairs=2, seed=3)
    assert len(one) == 2 and one == two
    assert stats["pairs_available"] == 5 and stats["pairs_used"] == 2
