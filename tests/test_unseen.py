import json
from pathlib import Path

import pytest
from invoice_audit.gst.gstin import check_gstin
from invoice_audit.synth.dataset import Plan

from smt import data, unseen


def recs(tmp_path: Path) -> list[data.Record]:
    return list(data.build_records(Plan("train", 6, seed=5, scan_share=0.0), tmp_path))


def test_new_gstin_is_valid_keeps_state_and_is_not_a_known_one() -> None:
    for original in sorted(unseen.known_entities()["gstins"]):
        g = unseen.new_gstin(original)
        assert check_gstin(g).ok and g[:2] == original[:2]
        assert g not in unseen.known_entities()["gstins"]
        assert g == unseen.new_gstin(original)


def test_new_names_are_not_known_names_and_are_deterministic() -> None:
    for original in sorted(unseen.known_entities()["names"]):
        assert unseen.new_name(original) not in unseen.known_entities()["names"]
        assert unseen.new_name(original) == unseen.new_name(original)


def test_rewrite_changes_prompt_and_answer_together(tmp_path: Path) -> None:
    for r in recs(tmp_path):
        v, ok = unseen.unseen_identity(r)
        assert ok
        old, new = json.loads(r.answer), json.loads(v.answer)
        for f in unseen.IDENTITY_FIELDS:
            if old.get(f):
                assert new[f] != old[f] and new[f] in v.prompt and old[f] not in v.prompt
        assert {k: x for k, x in old.items() if k not in unseen.IDENTITY_FIELDS} == {
            k: x for k, x in new.items() if k not in unseen.IDENTITY_FIELDS
        }
        assert v.id == r.id + "-unseen"


def test_unseen_variant_has_zero_entity_overlap_with_training(tmp_path: Path) -> None:
    rs = recs(tmp_path)
    assert unseen.entity_overlap(rs, rs)["share_all_seen"] == 1.0
    variant, skipped = unseen.unseen_variant(rs)
    assert skipped == 0 and unseen.entity_overlap(rs, variant)["all_identities_seen"] == 0


def test_record_is_left_alone_when_the_name_is_not_in_the_prompt() -> None:
    r = data.Record("x", "test", "l", False, 1, "nothing here", json.dumps({"supplier_name": "Foo Ltd"}), "h")
    assert unseen.unseen_identity(r) == (r, False)


@pytest.mark.slow
def test_build_data_writes_the_unseen_test_file_and_overlap_counts(tmp_path: Path) -> None:
    import subprocess
    import sys

    out, report = tmp_path / "d", tmp_path / "r.json"
    subprocess.run(
        [sys.executable, "-m", "smt.build_data", "--out", str(out), "--report", str(report), "--train-n", "6",
         "--dev-n", "4", "--scan-share", "0.0"],
        check=True, capture_output=True,
    )  # fmt: skip
    rep = json.loads(report.read_text())
    ov = rep["entity_overlap_with_train"]
    assert ov["test_unseen"]["all_identities_seen"] == 0
    assert (out / "test_unseen.jsonl").exists() and rep["test_unseen_records"] > 0
