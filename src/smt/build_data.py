"""Build the data version: nested training sets, the development set, the fixed test set, and the leakage report.

    python -m smt.build_data --out data/v1 --report results/data_report.json [--scan-share 0.0]

Training invoices come from Plan(split="train", seed=TRAIN_SEED) in the generator, development invoices from the
`dev` split (layout `banner`), and test invoices are exactly PLANS["test"]. Training sets of 500, 1000, 2000 and 4000
are prefixes of one 4000-invoice list. Scans need Tesseract: without it they are skipped, and the report says how many.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from invoice_audit.synth.dataset import PLANS, Plan

from smt.config import DATA_SIZES
from smt.data import Record, build_records, count_scanned, to_jsonl
from smt.leakage import assert_no_leakage, leakage_report
from smt.unseen import entity_overlap, unseen_variant

TRAIN_SEED = 1001  # the agent uses 11 for its own 300 training invoices, 22 dev, 33 test
DEV_SEED = 2002


def plans(train_n: int, dev_n: int, scan_share: float | None) -> dict[str, Plan]:
    def adj(p: Plan) -> Plan:
        return p if scan_share is None else dataclasses.replace(p, scan_share=scan_share)

    return {
        "train": adj(Plan("train", train_n, seed=TRAIN_SEED)),
        "dev": adj(Plan("dev", dev_n, seed=DEV_SEED)),
        "test": PLANS["test"],  # never adjusted: it must stay the agent's test split
    }


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=Path("results/data_report.json"))
    ap.add_argument("--train-n", type=int, default=max(DATA_SIZES))
    ap.add_argument("--dev-n", type=int, default=300)
    ap.add_argument("--scan-share", type=float, default=None, help="override the share of scans in train and dev only")
    ap.add_argument("--workers", type=int, default=1, help="threads reading documents (same result, faster)")
    a = ap.parse_args()
    ps = plans(a.train_n, a.dev_n, a.scan_share)
    recs: dict[str, list[Record]] = {k: list(build_records(p, workers=a.workers)) for k, p in ps.items()}
    hashes = {k: to_jsonl(v, a.out / f"{k}.jsonl") for k, v in recs.items()}
    for n in DATA_SIZES:
        if n <= len(recs["train"]):
            hashes[f"train_{n}"] = to_jsonl(recs["train"][:n], a.out / f"train_{n}.jsonl")
    variant, variant_skipped = unseen_variant(recs["test"])
    hashes["test_unseen"] = to_jsonl(variant, a.out / "test_unseen.jsonl")
    leak = leakage_report(recs["train"], recs["dev"], recs["test"])
    report = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"), "commit": commit(), "platform": platform.platform(),
        "plans": {k: {"count": p.count, "seed": p.seed, "scan_share": p.scan_share} for k, p in ps.items()},
        "scans_skipped_no_tesseract": {k: count_scanned(p) - sum(r.scanned for r in recs[k]) for k, p in ps.items()},
        "records": {k: len(v) for k, v in recs.items()}, "file_sha256": hashes, "leakage": leak,
        "entity_overlap_with_train": {
            "dev": entity_overlap(recs["train"], recs["dev"]), "test": entity_overlap(recs["train"], recs["test"]),
            "test_unseen": entity_overlap(recs["train"], variant),
        },
        "test_unseen_records": len(variant), "test_unseen_skipped_identity_not_in_text": variant_skipped,
    }  # fmt: skip
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2))
    assert_no_leakage(leak)
    print(json.dumps({k: report[k] for k in ("records", "scans_skipped_no_tesseract")}))


if __name__ == "__main__":
    main()
