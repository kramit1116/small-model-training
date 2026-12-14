import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from invoice_audit.synth.dataset import PLANS, generate

from smt.data import Record, text_hash
from smt.leakage import assert_no_leakage, leakage_report, near_duplicates, signature

BASE = (
    "Tax Invoice Shree Traders Pune GSTIN 27AAAAA0000A1Z5 Invoice No INV 1001 Date 12 03 2026 "
    "Bolt 10 Nos 5.00 Total 59.00"
)


def rec(i: str, layout: str, text: str, split: str = "train") -> Record:
    return Record(i, split, layout, False, 1, text, "{}", text_hash(text))


def test_signature_agreement_estimates_similarity() -> None:
    a = signature(BASE)
    assert (a == signature(BASE)).all()
    near = signature(BASE.replace("1001", "1002"))
    other = signature("completely different words about something else entirely unrelated to any invoice here today")
    assert (a == near).mean() > 0.5 > (a == other).mean()


def test_near_duplicates_finds_pairs_above_threshold_only() -> None:
    sigs = np.array([signature(BASE), signature(BASE + " extra"), signature("zebra " * 30 + "quartz mountain river")])
    pairs = near_duplicates(sigs, sigs, threshold=0.6, same=True)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_report_counts_exact_and_near_duplicates_and_layouts() -> None:
    train = [rec("a", "ledger", BASE), rec("b", "ledger", BASE), rec("c", "modern", BASE.replace("1001", "1002"))]
    dev = [rec("d", "banner", BASE, "dev")]
    test = [rec("t", "letterhead", "other words " * 20, "test")]
    r = leakage_report(train, dev, test, threshold=0.6)
    assert r["exact_duplicates_within_train"] == 1
    assert r["exact_shared_train_dev"] == 1 and r["exact_shared_train_test"] == 0
    assert r["near_duplicate_pairs_train_dev"] >= 1
    with pytest.raises(AssertionError, match="exact_shared_train_dev"):
        assert_no_leakage(r)


def test_shared_layout_between_train_and_test_is_refused() -> None:
    r = leakage_report([rec("a", "ledger", BASE)], [], [rec("t", "ledger", "x y z " * 10, "test")])
    with pytest.raises(AssertionError, match="layout"):
        assert_no_leakage(r)


def test_clean_split_passes() -> None:
    dev = [rec("d", "banner", "dev words " * 12, "dev")]
    test = [rec("t", "letterhead", "q w e " * 12, "test")]
    r = leakage_report([rec("a", "ledger", BASE)], dev, test)
    assert_no_leakage(r)


def test_test_split_is_the_one_the_agents_results_were_measured_on() -> None:
    """Same ids, layouts and scan flags as invoice-audit-agent's results/test-rules.json, so its Claude, rules and local
    results are comparable. (The generator is rerun here; only ids, layout and scanned flag are compared.)"""
    want = json.loads((Path(__file__).resolve().parents[1] / "vendor/invoice_audit/test_split_ids.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        got = [{"id": s.id, "layout": s.layout, "scanned": s.scanned} for s in generate(PLANS["test"], Path(tmp))]
    assert got == want["samples"]
