"""The unseen-identity variant of a split, and entity-overlap counts.

The generator draws suppliers and the buyer from short fixed lists, so a model can score well on supplier and buyer
names and GSTINs by remembering them. `unseen_identity` rewrites a record so that the four identity fields hold new
values: a made-up company name and a GSTIN with the same state code and a valid check character. The rewrite is
applied to the prompt and the answer together, so the answer stays copyable from the text. Where the exact printed
string is not in the prompt (a scan read with OCR errors), the record is left unchanged and counted in the report.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable

from invoice_audit.gst.gstin import check_character
from invoice_audit.synth.catalogue import BRANCHES, SELLERS

from smt.data import Record

IDENTITY_FIELDS = ("supplier_name", "supplier_gstin", "buyer_name", "buyer_gstin")
_FIRST = (
    "Kaveri",
    "Mahanadi",
    "Sabarmati",
    "Ghataprabha",
    "Penna",
    "Hemavati",
    "Pennar",
    "Tungi",
    "Sharavati",
    "Ulhas",
)
_SECOND = ("Alloy", "Gasket", "Valve", "Foundry", "Pump", "Coil", "Pipe", "Tool", "Drive", "Seal")
_SUFFIX = ("Works", "Traders", "Industries", "Enterprises", "Agencies", "Corporation")
_ALPHA = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def known_entities() -> dict[str, set[str]]:
    """Names and GSTINs the generator can print, by field kind."""
    parties = [s.party for s in SELLERS] + list(BRANCHES)
    return {"names": {p.name for p in parties}, "gstins": {p.gstin for p in parties}}


def _digest(value: str, salt: str) -> bytes:
    return hashlib.sha256(f"{salt}|{value}".encode()).digest()


def new_name(original: str, salt: str = "unseen-v1") -> str:
    d = _digest(original, salt)
    name = f"{_FIRST[d[0] % len(_FIRST)]} {_SECOND[d[1] % len(_SECOND)]} {_SUFFIX[d[2] % len(_SUFFIX)]}"
    return name if name not in known_entities()["names"] else name + " Ltd"


def new_gstin(original: str, salt: str = "unseen-v1") -> str:
    """Same state code, a new PAN-shaped body and serial, valid check character."""
    d = _digest(original, salt)
    pan = (
        "".join(_ALPHA[b % len(_ALPHA)] for b in d[:5])
        + f"{int.from_bytes(d[5:7], 'big') % 10000:04d}"
        + _ALPHA[d[7] % len(_ALPHA)]
    )
    body = f"{original[:2]}{pan}{1 + d[8] % 9}Z"
    out = body + check_character(body)
    return out if out not in known_entities()["gstins"] else new_gstin(out, salt)


def _replace(text: str, old: str, new: str) -> tuple[str, bool]:
    pattern = re.compile(re.escape(old))
    return pattern.subn(new, text)[0], bool(pattern.search(text))


def unseen_identity(rec: Record, salt: str = "unseen-v1") -> tuple[Record, bool]:
    """Return the record with new identities and whether every identity value was found in the prompt."""
    answer = json.loads(rec.answer)
    prompt, complete = rec.prompt, True
    for field in IDENTITY_FIELDS:
        old = answer.get(field)
        if not old:
            continue
        new = new_gstin(old, salt) if field.endswith("gstin") else new_name(old, salt)
        prompt, found = _replace(prompt, old, new)
        complete &= found
        answer[field] = new
    if not complete:
        return rec, False
    text = json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
    return dataclasses.replace(rec, id=rec.id + "-unseen", prompt=prompt, answer=text), True


def unseen_variant(records: Iterable[Record], salt: str = "unseen-v1") -> tuple[list[Record], int]:
    """The variant of every record that could be rewritten, and how many could not."""
    out, skipped = [], 0
    for r in records:
        v, ok = unseen_identity(r, salt)
        if ok:
            out.append(v)
        else:
            skipped += 1
    return out, skipped


def entity_overlap(train: list[Record], other: list[Record]) -> dict[str, float | int]:
    """Share of `other` records whose supplier and buyer (names and GSTINs) all also occur in training answers."""
    seen: dict[str, set[str]] = {f: set() for f in IDENTITY_FIELDS}
    for r in train:
        a = json.loads(r.answer)
        for f in IDENTITY_FIELDS:
            if a.get(f):
                seen[f].add(a[f])
    per_field = {f: 0 for f in IDENTITY_FIELDS}
    all_seen = 0
    for r in other:
        a = json.loads(r.answer)
        hits = [(a.get(f) or "") in seen[f] for f in IDENTITY_FIELDS if a.get(f)]
        for f in IDENTITY_FIELDS:
            per_field[f] += bool(a.get(f)) and a[f] in seen[f]
        all_seen += bool(hits) and all(hits)
    n = max(len(other), 1)
    return {"records": len(other), "all_identities_seen": all_seen, "share_all_seen": round(all_seen / n, 4),
            **{f"seen_{f}": c for f, c in per_field.items()}}  # fmt: skip
