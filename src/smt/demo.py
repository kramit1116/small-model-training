"""Read one invoice PDF and print the fields as JSON.

    python -m smt.demo --sample                          # makes a sample invoice PDF, reads it with the rules reader
    python -m smt.demo invoice.pdf                       # rules reader: no model, no download
    python -m smt.demo invoice.pdf --model Qwen/Qwen3.5-0.8B --adapter path/to/adapter

The default reader is the regex reader of invoice-audit-agent; it needs nothing but the packages of `.[data]`. With
`--model` the page text goes to a causal language model (optionally with a LoRA adapter: a
folder, or a Hub id such as kramit1116/qwen3.5-0.8b-gst-invoice-lora). Scanned pages need Tesseract. The answer is printed as it came, so a model that
writes broken JSON shows broken JSON; `valid` says whether the agent's own parser accepts it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from smt import vendor  # noqa: F401
from smt.vendor import ensure


def read_prompt(pdf: Path, work: Path) -> str:
    """The prompt the model sees: the agent's `document_prompt` over the lines of the document."""
    from invoice_audit.documents.layout import document_lines
    from invoice_audit.documents.reader import read_document
    from invoice_audit.extraction.model_reader import document_prompt

    return str(document_prompt(document_lines(read_document(pdf, work / "pages"))))


def rules_answer(prompt: str) -> str:
    from invoice_audit.extraction.rules_reader import read_with_rules

    from smt.data import answer_text
    from smt.evaluate import lines_from_prompt

    return str(answer_text(read_with_rules(lines_from_prompt(prompt, False))))


def model_answer(
    prompt: str, base: str, revision: str | None, adapter: Path | None, schema_prompt: bool, max_new: int, tiny: bool
) -> str:
    from invoice_audit.extraction.model_reader import SCHEMA

    from smt.data import SYSTEM
    from smt.generate import answer_batch, build_messages, fewshot_system, load_model

    system = fewshot_system(SYSTEM, SCHEMA) if schema_prompt else SYSTEM
    model, tok = load_model(base, revision, [adapter] if adapter else [], tiny, [{"prompt": prompt, "answer": "{}"}])
    answers, _ = answer_batch(model, tok, [build_messages(system, prompt)], max_new)
    return answers[0]


def is_valid(answer: str) -> bool:
    """Whether the agent's parser accepts the answer (the valid-output rate of the evaluation)."""
    from invoice_audit.extraction.model_reader import _parse

    try:
        _, problems = _parse(answer)
    except Exception:  # a broken answer is the thing being reported, not an error of the demo
        return False
    return not problems


def sample_pdf(work: Path) -> Path:
    """One digital invoice from the generator (a layout used in training), written to `work`."""
    from invoice_audit.synth.dataset import Plan, generate

    first = next(iter(generate(Plan("demo", 1, seed=7, clean_share=1.0, scan_share=0.0, layouts=("train",)), work)))
    return Path(work / first.file)


def run(args: argparse.Namespace, work: Path) -> dict[str, Any]:
    ensure()
    pdf = sample_pdf(work) if args.sample else args.pdf
    if pdf is None:
        raise SystemExit("give an invoice PDF or --sample")
    prompt = read_prompt(pdf, work)
    if args.model or args.tiny:
        answer = model_answer(
            prompt, args.model, args.revision, args.adapter, args.schema_prompt, args.max_new, args.tiny
        )
        reader = f"model {args.model or 'tiny'}" + (f" + adapter {args.adapter}" if args.adapter else "")
    else:
        answer, reader = rules_answer(prompt), "rules (no model)"
    try:
        fields: Any = json.loads(answer)
    except json.JSONDecodeError:
        fields = None
    return {"file": str(pdf), "reader": reader, "valid": is_valid(answer), "fields": fields, "raw_answer": answer}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="?", type=Path, help="invoice PDF to read")
    ap.add_argument("--sample", action="store_true", help="generate a sample invoice and read that")
    ap.add_argument("--model", default="", help="Hugging Face model id; without it the rules reader is used")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--adapter", type=Path, default=None, help="LoRA adapter folder")
    ap.add_argument("--schema-prompt", action="store_true", help="the few-shot system prompt (schema in words)")
    ap.add_argument("--max-new", type=int, default=700)
    ap.add_argument("--tiny", action="store_true", help="random tiny model, for tests only")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        result = run(args, Path(tmp))
    json.dump(result, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
