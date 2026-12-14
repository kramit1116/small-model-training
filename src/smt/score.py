"""Score a file of answers against a records file and write a results JSON.

    python -m smt.score --records data/v1/test.jsonl --answers runs/x/answers.jsonl --name sft --out results/x.json
    python -m smt.score --records data/v1/test.jsonl --rules --name rules --out results/test_rules.json

`--baseline <results file>` adds a paired bootstrap interval of this system minus that one (the baseline file must come
from the same records; it stores the per-invoice results).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from smt import vendor  # noqa: F401
from smt.baselines import rules_answers
from smt.data import Record
from smt.evaluate import (
    bootstrap_ci,
    load_answers,
    mean_field_accuracy,
    paired_bootstrap,
    score_all,
    summarise,
)


def load_records(path: Path) -> list[Record]:
    return [Record(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(records: list[Record], answers: dict[str, str], name: str, baseline: Path | None = None) -> dict[str, object]:
    results = score_all(records, answers)
    per_invoice = mean_field_accuracy(results)
    out: dict[str, object] = {
        "name": name,
        "summary": dataclasses.asdict(summarise(results)),
        "mean_field_accuracy_per_invoice": bootstrap_ci(per_invoice),
        "fully_correct_rate_ci": bootstrap_ci([float(r.fully_correct) for r in results]),
        "per_invoice": [dataclasses.asdict(r) for r in results],
    }
    if baseline is not None:
        base = json.loads(baseline.read_text())
        if [r["id"] for r in base["per_invoice"]] != [r.id for r in results]:
            raise ValueError("the baseline was scored on different invoices")
        theirs = [sum(r["fields"].values()) / len(r["fields"]) if r["fields"] else 0.0 for r in base["per_invoice"]]
        out["vs_baseline"] = {
            "baseline": base["name"],
            "mean_field_accuracy_difference": paired_bootstrap(per_invoice, theirs),
            "fully_correct_difference": paired_bootstrap(
                [float(r.fully_correct) for r in results], [float(r["fully_correct"]) for r in base["per_invoice"]]
            ),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--rules", action="store_true", help="use the agent's rules reader as the system")
    ap.add_argument("--name", required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if bool(a.answers) == a.rules:
        ap.error("give exactly one of --answers or --rules")
    records = load_records(a.records)
    answers = rules_answers(records) if a.rules else load_answers(str(a.answers))
    result = run(records, answers, a.name, a.baseline)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    s = result["summary"]
    assert isinstance(s, dict)
    print(json.dumps({k: s[k] for k in ("invoices", "valid_output_rate", "fully_correct", "line_f1")}))


if __name__ == "__main__":
    main()
