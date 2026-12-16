"""Preference pairs from the model's own samples, scored field by field with the agent's scoring path.

For one invoice with several sampled answers the quality of an answer is the tuple
(fully correct, share of correct fields, valid JSON). A pair is (chosen, rejected):

- chosen is the best sample when that sample is fully correct (on-policy);
- otherwise chosen is the gold answer (off-policy, counted and reported, because a pair made mostly of gold answers
  makes DPO behave like more SFT);
- rejected is the worst sample, and only a sample that is not fully correct can be rejected.

Invoices where every sample is fully correct give no pair.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any

from smt.data import Record
from smt.evaluate import InvoiceResult, score_one


def quality(res: InvoiceResult) -> tuple[bool, float, bool]:
    share = sum(res.fields.values()) / len(res.fields) if res.fields else 0.0
    return (res.fully_correct, share, res.valid)


def build_pairs(
    records: Sequence[Record], samples: dict[str, list[str]], max_pairs: int | None = None, seed: int = 1
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pairs as {"id", "prompt", "chosen", "rejected", "on_policy"} and statistics about them."""
    pairs: list[dict[str, Any]] = []
    all_correct = no_samples = 0
    for rec in records:
        answers = samples.get(rec.id) or []
        if not answers:
            no_samples += 1
            continue
        scored = [(quality(score_one(rec, a)), i) for i, a in enumerate(answers)]
        wrong = [(q, i) for q, i in scored if not q[0]]
        if not wrong:
            all_correct += 1
            continue
        worst = min(wrong, key=lambda t: (t[0], t[1]))
        best = max(scored, key=lambda t: (t[0], -t[1]))
        on_policy = best[0][0]
        chosen = answers[best[1]] if on_policy else rec.answer
        if chosen.strip() == answers[worst[1]].strip():
            continue
        pairs.append(
            {
                "id": rec.id,
                "prompt": rec.prompt,
                "chosen": chosen,
                "rejected": answers[worst[1]],
                "on_policy": on_policy,
            }
        )
    available = len(pairs)
    if max_pairs is not None and available > max_pairs:
        pairs = random.Random(seed).sample(pairs, max_pairs)
    stats = {
        "invoices": len(records),
        "without_samples": no_samples,
        "all_samples_correct": all_correct,
        "pairs_available": available,
        "pairs_used": len(pairs),
        "on_policy_share": round(sum(p["on_policy"] for p in pairs) / len(pairs), 4) if pairs else 0.0,
        "invalid_rejected_share": round(_invalid_share(records, pairs), 4) if pairs else 0.0,
    }
    return pairs, stats


def _invalid_share(records: Sequence[Record], pairs: list[dict[str, Any]]) -> float:
    by_id = {r.id: r for r in records}
    return sum(not score_one(by_id[p["id"]], p["rejected"]).valid for p in pairs) / len(pairs)


def write_pairs(path: Any, pairs: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(p) + "\n" for p in pairs), encoding="utf-8")


def main() -> None:
    import argparse
    from pathlib import Path

    from smt.score import load_records

    ap = argparse.ArgumentParser(description="Build preference pairs from `smt.generate --samples` output.")
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    got = {}
    for line in a.samples.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            got[row["id"]] = row["answers"]
    records = [r for r in load_records(a.records) if r.id in got]
    pairs, stats = build_pairs(records, got, a.max_pairs, a.seed)
    write_pairs(a.out, pairs)
    a.stats.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
