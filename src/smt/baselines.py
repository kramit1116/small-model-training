"""Baselines that need no GPU: the agent's rules reader run on the same record text."""

from __future__ import annotations

from collections.abc import Sequence

from invoice_audit.extraction.rules_reader import read_with_rules

from smt import vendor  # noqa: F401
from smt.data import Record, answer_text
from smt.evaluate import lines_from_prompt


def rules_answers(records: Sequence[Record]) -> dict[str, str]:
    """The answer text the rules reader gives for each record, in the same format a model must produce."""
    return {r.id: answer_text(read_with_rules(lines_from_prompt(r.prompt, r.scanned))) for r in records}
