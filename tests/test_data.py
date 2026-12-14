import shutil
from pathlib import Path

import pytest
from invoice_audit.domain.invoice import RawInvoice, RawLine
from invoice_audit.extraction.model_reader import SCHEMA, _parse
from invoice_audit.synth.dataset import Plan

from smt import (
    data,
    vendor,  # noqa: F401
)


def raw() -> RawInvoice:
    return RawInvoice(
        supplier_name="Shree Traders", supplier_gstin="27AAAAA0000A1Z5", invoice_number="INV/1",
        lines=[RawLine(description="Bolt", quantity="10", unit="Nos", unit_price="5.00", taxable_value="50.00")],
        taxable_total="50.00", cgst_rate="9", cgst_amount="4.50", sgst_rate="9", sgst_amount="4.50",
        grand_total="59.00",
    )  # fmt: skip


def test_answer_round_trips_through_the_agents_own_parser() -> None:
    import json

    original = raw()
    parsed, problems = _parse(data.answer_text(original))
    assert problems == [] and parsed == original
    assert json.loads(data.answer_text(original))["taxes"][0] == {"kind": "CGST", "rate": "9", "amount": "4.50"}


def test_answer_keys_follow_the_agents_schema_order() -> None:
    assert list(data.answer_dict(raw())) == list(SCHEMA["properties"])


def test_igst_only_invoice_has_one_tax_entry_and_none_has_empty_list() -> None:
    igst = RawInvoice(igst_rate="18", igst_amount="9.00")
    assert [t["kind"] for t in data.answer_dict(igst)["taxes"]] == ["IGST"]
    assert data.answer_dict(RawInvoice())["taxes"] == []


def test_text_hash_ignores_case_spacing_and_punctuation() -> None:
    assert data.text_hash("Invoice No: A-1 | Total 5.00") == data.text_hash("invoice  no a 1   total 5 00")
    assert data.text_hash("a 1") != data.text_hash("a 2")


def test_digital_documents_become_records_with_the_agents_prompt_shape(tmp_path: Path) -> None:
    recs = list(data.build_records(Plan("train", 4, seed=3, scan_share=0.0), tmp_path))
    assert len(recs) == 4
    for r in recs:
        assert r.prompt.startswith("<document>\n") and r.prompt.endswith("\n</document>") and " | " in r.prompt
        assert r.answer.startswith('{"supplier_name"') and not r.scanned


def test_records_are_deterministic_and_the_file_hash_names_the_data(tmp_path: Path) -> None:
    plan = Plan("train", 3, seed=5, scan_share=0.0)
    a = list(data.build_records(plan))
    b = list(data.build_records(plan))
    assert a == b
    assert data.to_jsonl(a, tmp_path / "a.jsonl") == data.to_jsonl(b, tmp_path / "b.jsonl")


def test_scanned_documents_are_skipped_without_tesseract_and_counted() -> None:
    import shutil

    plan = Plan("train", 6, seed=7, scan_share=1.0)
    n_scans = data.count_scanned(plan)
    assert n_scans == 6
    if shutil.which("tesseract") is None:
        assert list(data.build_records(plan)) == []
    else:
        pytest.skip("tesseract present: scans are read, not skipped")


def test_scan_share_override_never_touches_the_test_plan() -> None:
    from invoice_audit.synth.dataset import PLANS

    from smt.build_data import plans

    ps = plans(10, 5, 0.0)
    assert ps["test"] == PLANS["test"] and ps["train"].scan_share == 0.0 and ps["dev"].scan_share == 0.0
    assert ps["train"].seed not in (11, 22, 33) and ps["dev"].seed not in (11, 22, 33)


def test_threaded_reading_gives_the_same_records_in_the_same_order(tmp_path: Path) -> None:
    plan = Plan("train", 5, seed=4, scan_share=0.0)
    one = list(data.build_records(plan, tmp_path / "a"))
    many = list(data.build_records(plan, tmp_path / "b", workers=4))
    assert one == many and len(one) == 5


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs Tesseract")
def test_scanned_documents_read_in_threads_match_the_single_thread_result(tmp_path: Path) -> None:
    plan = Plan("train", 4, seed=3, scan_share=1.0)
    assert list(data.build_records(plan, tmp_path / "a", workers=3)) == list(data.build_records(plan, tmp_path / "b"))
