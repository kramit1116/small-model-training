"""Training and evaluation records built with invoice-audit-agent's own generator and document layer.

A record holds exactly what a reader sees and should answer: `prompt` is the agent's `document_prompt` over the lines of
the document, `answer` is the compact JSON of the agent's model schema (fields as printed strings, taxes as a list).
Nothing here re-implements the agent's text path or schema; it calls the vendored modules.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from invoice_audit.documents.layout import document_lines
from invoice_audit.documents.ocr import OcrUnavailable
from invoice_audit.documents.reader import read_document
from invoice_audit.domain.invoice import RawInvoice
from invoice_audit.extraction.model_reader import SYSTEM, document_prompt
from invoice_audit.synth.dataset import Plan, Sample, generate

TAX_KINDS = ("cgst", "sgst", "igst")
_TAX_FIELDS = {f"{k}_{part}" for k in TAX_KINDS for part in ("rate", "amount")}


def answer_dict(raw: RawInvoice) -> dict[str, Any]:
    """The model's answer for `raw`, in the agent's schema: the six tax fields become a `taxes` list.

    Key order follows `RawInvoice` with `taxes` last, as in the agent's JSON schema, so that the same text is produced
    every time. This is the inverse of the agent's `_parse` (tested).
    """
    full = raw.model_dump()
    out: dict[str, Any] = {k: v for k, v in full.items() if k not in _TAX_FIELDS}
    out["taxes"] = [
        {"kind": kind.upper(), "rate": full[f"{kind}_rate"], "amount": full[f"{kind}_amount"]}
        for kind in TAX_KINDS
        if full[f"{kind}_rate"] is not None or full[f"{kind}_amount"] is not None
    ]
    return out


def answer_text(raw: RawInvoice) -> str:
    return json.dumps(answer_dict(raw), ensure_ascii=False, separators=(",", ":"))


def normalised_text(prompt: str) -> str:
    """Lower-case words only, for exact and near-duplicate detection."""
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z]+", " ", prompt.lower())).strip()


def text_hash(prompt: str) -> str:
    return hashlib.sha256(normalised_text(prompt).encode()).hexdigest()[:16]


@dataclass(slots=True)
class Record:
    id: str
    split: str
    layout: str
    scanned: bool
    seed: int
    prompt: str
    answer: str
    text_hash: str


def build_records(plan: Plan, work: Path | None = None, workers: int = 1) -> Iterator[Record]:
    """Generate `plan`, read each document the way the agent does, and yield records in plan order.

    Scanned documents need Tesseract. When it is missing they are skipped (the Kaggle build has it), and the caller
    can count them with `count_scanned`. Reading runs a subprocess per document, so `workers` threads speed it up
    without changing the result or the order.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) if work is None else work
        samples = list(generate(plan, root / "files"))
        found: list[Record | None]
        if workers <= 1:
            found = [_record(s, root, plan.seed) for s in samples]
        else:
            # Tesseract starts one OpenMP thread per core. The reader limits CPU seconds per process, so with several
            # documents at once the threads would use up that limit: one thread each, parallelism from our workers.
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
            with ThreadPoolExecutor(workers) as pool:
                found = list(pool.map(lambda s: _record(s, root, plan.seed), samples))
        for rec in found:
            if rec is not None:
                yield rec


def _record(sample: Sample, root: Path, seed: int) -> Record | None:
    try:
        doc = read_document(root / "files" / sample.file, root / "pages" / sample.id)
    except OcrUnavailable:
        return None
    prompt = document_prompt(document_lines(doc))
    answer = answer_text(sample.printed)
    return Record(sample.id, sample.split, sample.layout, sample.scanned, seed, prompt, answer, text_hash(prompt))


def build_example_records(plan: Plan, k: int, work: Path | None = None) -> list[Record]:
    """The records `pick_examples` would choose from `build_records(plan)`, reading only those `k` documents.

    Generating the plan is cheap; reading (Tesseract for scans) is what takes minutes, so the 4,000-invoice train split
    need not be read just to show 3 examples in a prompt. Same result as picking from the full build when nothing is
    skipped (tested).
    """
    from smt.generate import pick_indices

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) if work is None else work
        samples = list(generate(plan, root / "files"))
        chosen = [samples[i] for i in pick_indices([s.layout for s in samples], k)]
        found = [_record(s, root, plan.seed) for s in chosen]
        return [r for r in found if r is not None]


def count_scanned(plan: Plan) -> int:
    """How many documents of `plan` are scans (needs the generator only, no OCR)."""
    with tempfile.TemporaryDirectory() as tmp:
        return sum(1 for s in generate(plan, Path(tmp)) if s.scanned)


def to_jsonl(records: list[Record], path: Path) -> str:
    """Write records and return the SHA-256 of the file, which names this data version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(asdict(r), ensure_ascii=False, sort_keys=True) + "\n" for r in records)
    path.write_text(body, encoding="utf-8")
    return hashlib.sha256(body.encode()).hexdigest()


__all__ = [
    "SYSTEM",
    "Record",
    "answer_dict",
    "answer_text",
    "build_example_records",
    "build_records",
    "text_hash",
    "to_jsonl",
]
