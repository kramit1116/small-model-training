"""Data for the large-model job: the test split and only the few-shot examples of the train split.

    python -m smt.build_job_data --out data --examples 3

`scripts/claude_job.sh` used to rebuild the whole 4,000-invoice train split to pick 3 examples, which does not fit the
job's time limit. This writes `test.jsonl` (all of the test split, read in full) and `train.jsonl` holding only the
examples `smt.generate.pick_examples` picks from the full train split. The test file's hash is checked against
`results/data_report.json` by the caller; each example is checked against the full-build record by `tests/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from smt.build_data import TRAIN_SEED, plans
from smt.config import DATA_SIZES
from smt.data import build_example_records, build_records, to_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--train-n", type=int, default=max(DATA_SIZES))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ps = plans(a.train_n, 10, None)
    test_hash = to_jsonl(list(build_records(ps["test"], workers=a.workers)), a.out / "test.jsonl")
    ex = build_example_records(ps["train"], a.examples)
    to_jsonl(ex, a.out / "train.jsonl")
    print({"test_sha256": test_hash, "examples": [r.id for r in ex], "train_seed": TRAIN_SEED})


if __name__ == "__main__":
    main()
