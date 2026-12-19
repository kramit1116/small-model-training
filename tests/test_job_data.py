from dataclasses import asdict
from pathlib import Path

from invoice_audit.synth.dataset import Plan

from smt.build_data import TRAIN_SEED
from smt.data import build_example_records, build_records
from smt.generate import pick_examples, pick_indices


def test_pick_indices_matches_pick_examples() -> None:
    rows = [{"layout": n, "id": str(i)} for i, n in enumerate("bcabcacb")]
    idx = pick_indices([r["layout"] for r in rows], 4)
    assert [rows[i] for i in idx] == pick_examples(rows, 4)
    assert [rows[i]["layout"] for i in idx] == ["a", "b", "c", "a"]


def test_examples_equal_picking_from_the_full_build(tmp_path: Path) -> None:
    plan = Plan("train", 18, seed=TRAIN_SEED, scan_share=0.0)
    full = [asdict(r) for r in build_records(plan, workers=2)]
    want = pick_examples(full, 3)
    got = [asdict(r) for r in build_example_records(plan, 3)]
    assert got == want and len(got) == 3
