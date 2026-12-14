"""Score answers with invoice-audit-agent's own scoring path, per invoice, with paired bootstrap intervals.

An answer text goes through the agent's `_parse` (valid-output check), `build_extraction` (the page must contain the
value, then it is parsed into a typed value) and `ReadingScore` (the agent's field and line-item scoring). The page
lines are rebuilt from the record's prompt text (`lines_from_prompt`), so scoring needs nothing but the JSONL records.

Differences from the agent's own evaluation, on purpose: one model call per invoice (the agent's optional second
"check these fields" call is not used), and for scanned records the word confidences are a constant 0.9 because the
prompt text does not carry them. The README says so next to the numbers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from invoice_audit.documents.layout import Cell, Line
from invoice_audit.documents.model import Word
from invoice_audit.evals.scoring import ReadingScore
from invoice_audit.extraction.build import build_extraction
from invoice_audit.extraction.model_reader import _parse

from smt import vendor  # noqa: F401
from smt.data import Record

SCAN_CONFIDENCE = 0.9


def lines_from_prompt(prompt: str, scanned: bool) -> list[Line]:
    """Rebuild page lines from the text inside `<document>`: one Line per row, one Cell per ' | ' part."""
    rows = prompt.removeprefix("<document>\n").removesuffix("\n</document>").split("\n")
    conf = SCAN_CONFIDENCE if scanned else None
    out: list[Line] = []
    for r, row in enumerate(rows):
        cells = []
        for c, text in enumerate(row.split(" | ")):
            words = [
                Word(text=w, x0=c + i / 100, y0=r, x1=c + i / 100 + 0.005, y1=r + 0.5, confidence=conf)
                for i, w in enumerate(text.split())
            ]
            if words:
                cells.append(Cell(words))
        if cells:
            out.append(Line(page=1, words=[w for c in cells for w in c.words], cells=cells))
    return out


@dataclass(slots=True)
class InvoiceResult:
    id: str
    valid: bool
    fully_correct: bool
    fields: dict[str, bool]  # per field name: correct or not, only fields that exist in the truth or were wrong
    lines_found: int
    lines_expected: int
    lines_given: int


def score_one(rec: Record, answer: str) -> InvoiceResult:
    printed, _ = _parse(rec.answer)
    raw, problems = _parse(answer)
    extraction = build_extraction(raw, lines_from_prompt(rec.prompt, rec.scanned), "model")
    score = ReadingScore()
    perfect = score.add(printed, extraction.invoice)
    fields = {n: s.wrong + s.missed == 0 for n, s in score.fields.items() if s.correct + s.wrong + s.missed}
    return InvoiceResult(
        rec.id, not problems, perfect, fields,
        score.lines["found"], score.lines["expected"], score.lines["given"],
    )  # fmt: skip


def score_all(records: Sequence[Record], answers: dict[str, str]) -> list[InvoiceResult]:
    """Score every record; an invoice with no answer counts as an invalid, empty reading."""
    return [score_one(r, answers.get(r.id, "")) for r in records]


@dataclass(slots=True)
class Summary:
    invoices: int
    valid_output_rate: float
    fully_correct: int
    fully_correct_rate: float
    field_accuracy: dict[str, float] = field(default_factory=dict)
    line_precision: float = 0.0
    line_recall: float = 0.0
    line_f1: float = 0.0


def summarise(results: Sequence[InvoiceResult]) -> Summary:
    n = len(results)
    acc: dict[str, list[bool]] = {}
    for r in results:
        for name, ok in r.fields.items():
            acc.setdefault(name, []).append(ok)
    found, exp, given = (sum(getattr(r, k) for r in results) for k in ("lines_found", "lines_expected", "lines_given"))
    p, rc = (found / given if given else 0.0), (found / exp if exp else 0.0)
    return Summary(
        invoices=n,
        valid_output_rate=sum(r.valid for r in results) / n if n else 0.0,
        fully_correct=sum(r.fully_correct for r in results),
        fully_correct_rate=sum(r.fully_correct for r in results) / n if n else 0.0,
        field_accuracy={k: round(sum(v) / len(v), 4) for k, v in sorted(acc.items())},
        line_precision=round(p, 4),
        line_recall=round(rc, 4),
        line_f1=round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
    )


def mean_field_accuracy(results: Sequence[InvoiceResult]) -> list[float]:
    """One number per invoice for paired comparison: the share of its scored fields that are correct."""
    return [sum(r.fields.values()) / len(r.fields) if r.fields else 0.0 for r in results]


def paired_bootstrap(a: Sequence[float], b: Sequence[float], draws: int = 10000, seed: int = 0) -> dict[str, float]:
    """Mean of a - b over the same invoices with a 95 % percentile interval from resampling invoices."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must have the same non-zero length")
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_difference": round(float(d.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def bootstrap_ci(x: Sequence[float], draws: int = 10000, seed: int = 0) -> dict[str, float]:
    """Mean of one sample with a 95 % percentile interval."""
    v = np.asarray(x, dtype=float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(v.mean()), 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}


def load_answers(path: str) -> dict[str, str]:
    """A JSONL file of {"id": ..., "answer": ...}."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["id"]] = row["answer"]
    return out
