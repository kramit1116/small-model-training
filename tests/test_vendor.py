"""The vendored copy of invoice-audit-agent is what the record says it is, is complete, and works."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from pathlib import Path

import pytest

from smt.config import DEV_LAYOUT, TRAIN_LAYOUTS

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "vendor/invoice_audit"
SRC = ROOT / "vendor/invoice_audit_src"


def test_commit_is_recorded_as_a_full_hash() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", (RECORD / "COMMIT").read_text().strip())


def test_every_vendored_file_matches_its_recorded_hash_and_nothing_else_is_there() -> None:
    hashes: dict[str, str] = json.loads((RECORD / "HASHES.json").read_text())
    on_disk = {str(p.relative_to(SRC)) for p in SRC.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert on_disk == set(hashes), "vendored tree and HASHES.json list different files"
    for rel, want in hashes.items():
        assert hashlib.sha256((SRC / rel).read_bytes()).hexdigest() == want, f"{rel} was edited after vendoring"


def test_licence_travels_with_the_copy() -> None:
    assert "MIT License" in (RECORD / "LICENSE").read_text()


def test_every_vendored_module_imports() -> None:
    for p in SRC.rglob("*.py"):
        name = ".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
        importlib.import_module(name)


def test_layout_names_match_the_config_constants() -> None:
    from invoice_audit.synth.layouts import LAYOUTS

    assert tuple(sorted(LAYOUTS["train"])) == tuple(sorted(TRAIN_LAYOUTS))
    assert list(LAYOUTS["dev"]) == [DEV_LAYOUT]
    assert set(LAYOUTS["test"]) == {"letterhead", "counterfoil"}


def test_generator_is_deterministic_and_gives_targets(tmp_path: Path) -> None:
    from invoice_audit.synth.dataset import Plan, generate

    plan = Plan(split="train", count=4, seed=3, scan_share=0.0)
    a = [(s.id, s.layout, s.target) for s in generate(plan, tmp_path / "a")]
    b = [(s.id, s.layout, s.target) for s in generate(plan, tmp_path / "b")]
    assert a == b and len(a) == 4
    assert {layout for _, layout, _ in a} <= set(TRAIN_LAYOUTS)
    assert "invoice_number" in a[0][2]


@pytest.mark.parametrize("module", ["invoice_audit.synth.world", "invoice_audit.evals.scoring"])
def test_modules_have_no_missing_third_party_imports(module: str) -> None:
    importlib.import_module(module)
