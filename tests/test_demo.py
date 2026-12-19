"""The demo reads a generated invoice PDF end to end; the model path runs on the tiny random model."""

import json

import pytest

from smt import demo


def test_rules_demo_reads_a_sample_invoice(capsys: pytest.CaptureFixture[str]) -> None:
    code = demo.main(["--sample"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["valid"] is True
    assert out["reader"].startswith("rules")
    assert out["fields"]["invoice_number"] and out["fields"]["lines"]


def test_demo_needs_a_file_or_sample() -> None:
    with pytest.raises(SystemExit):
        demo.main([])


def test_is_valid_rejects_broken_json_and_wrong_schema() -> None:
    assert not demo.is_valid("not json")
    assert not demo.is_valid('{"invoice_number": 5}')


def test_tiny_model_demo_reports_invalid_output_instead_of_hiding_it(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    code = demo.main(["--sample", "--tiny", "--max-new", "5"])
    out = json.loads(capsys.readouterr().out)
    assert out["reader"] == "model tiny" and code == 1 and out["valid"] is False  # a random model cannot read invoices
