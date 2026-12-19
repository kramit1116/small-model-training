"""Training time, generation latency and GPU cost per 1,000 invoices, from the saved result folders.

    python scripts/cost_report.py --usd-per-gpu-hour 0.35 --out results/cost_latency_2026-12-19.json

Everything except the price is read from `steps.json` (seconds per step of the Kaggle run) and `generate_stats_test.json`
(seconds and tokens for the 150 test invoices) in each folder. Kaggle gives the T4 as free weekly quota, so the dollar
figure is only an assumption: the rate is an input, not a measurement. Latency is wall-clock for a batch of 8 (4 for the
few-shot rows) on one T4 in fp16 with Hugging Face generate, not a serving benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = {  # label: (folder, folder holding the generate stats, steps key for training or None)
    "sft-r16-n2000-s1": ("sft-r16-n2000-s1_2026-12-15", ".", "train"),
    "sft-r16-n2000-s2": ("sft-r16-n2000-s2_2026-12-16", ".", "sft-r16-n2000-s2:train"),
    "sft-r16-n2000-s3": ("sft-r16-n2000-s3_2026-12-16", ".", "sft-r16-n2000-s3:train"),
    "sft-r16-n1000-s1": ("sft-r16-n1000-s1_2026-12-16", ".", "sft-r16-n1000-s1:train"),
    "sft-r16-n500-s1": ("sft-r16-n500-s1_2026-12-16", ".", "sft-r16-n500-s1:train"),
    "few-shot base (no training)": ("fewshot3_2026-12-15", ".", None),
    "sft+dpo round 3, SFT part": ("sft-dpo-r16-n2000-s1_round3_2026-12-19", "sft", "train"),
    "sft+dpo round 3, DPO part": ("sft-dpo-r16-n2000-s1_round3_2026-12-19", "dpo", "dpo-train"),
}


def row(results: Path, folder: str, sub: str, train_key: str | None, rate: float) -> dict[str, object]:
    base = results / folder
    steps = json.loads((base / "steps.json").read_text())
    stats = json.loads((base / sub / "generate_stats_test.json").read_text())
    train_s = steps[train_key]["seconds"] if train_key and train_key in steps else None
    per_1000 = stats["seconds"] / stats["invoices"] * 1000
    return {
        "train_seconds": train_s,
        "train_cost_usd_at_assumed_rate": None if train_s is None else round(train_s / 3600 * rate, 2),
        "test_invoices": stats["invoices"],
        "generate_seconds_per_invoice": round(stats["seconds"] / stats["invoices"], 2),
        "generate_tokens_per_invoice": round(stats["generated_tokens"] / stats["invoices"], 1),
        "generate_seconds_per_1000_invoices": round(per_1000),
        "generate_cost_per_1000_invoices_usd_at_assumed_rate": round(per_1000 / 3600 * rate, 3),
        "batch": stats["batch"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--usd-per-gpu-hour", type=float, required=True, help="an assumed price, not a measurement")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = {
        "assumed_usd_per_gpu_hour": a.usd_per_gpu_hour,
        "note": "rate is an assumption; the runs used free Kaggle T4 quota. Times are measured.",
        "rows": {k: row(a.results, f, s, t, a.usd_per_gpu_hour) for k, (f, s, t) in RUNS.items()},
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["rows"].items():  # type: ignore[attr-defined]
        print(k, v["train_seconds"], v["generate_seconds_per_1000_invoices"])


if __name__ == "__main__":
    main()
