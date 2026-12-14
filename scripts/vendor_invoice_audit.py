"""Copy the parts of invoice-audit-agent this project needs into vendor/, and record what was copied.

The source repository is private and Kaggle cannot install it, so the generator, the document layer, the schema and
the scorer are vendored. `vendor/invoice_audit/COMMIT` names the source commit and `HASHES.json` holds a SHA-256 for
every copied file; `tests/test_vendor.py` fails if either no longer matches, so the copy cannot drift silently.

    python scripts/vendor_invoice_audit.py --source /path/to/invoice-audit-agent
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOTS = [
    "invoice_audit.synth.dataset",
    "invoice_audit.documents.reader",
    "invoice_audit.evals.scoring",
    "invoice_audit.extraction.model_reader",
    "invoice_audit.synth.layouts",
    "invoice_audit.extraction.rules_reader",
]
EXTRA = [  # non-Python files the code loads at run time
    "invoice_audit/synth/fonts/Hind-Bold.ttf",
    "invoice_audit/synth/fonts/Hind-Regular.ttf",
    "invoice_audit/synth/fonts/OFL.txt",
    "invoice_audit/gst/data/rates.json",
]
DEST = Path("vendor/invoice_audit_src")
RECORD = Path("vendor/invoice_audit")


def module_file(src: Path, module: str) -> Path | None:
    base = src / module.replace(".", "/")
    if base.with_suffix(".py").exists():
        return base.with_suffix(".py")
    if (base / "__init__.py").exists():
        return base / "__init__.py"
    return None


def imports_of(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.startswith("invoice_audit"):
                found.add(node.module)
                found.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.startswith("invoice_audit"))
    return found


def closure(src: Path) -> list[Path]:
    """Every source file reachable from ROOTS through `invoice_audit` imports, with parent packages."""
    seen: set[Path] = set()
    todo = list(ROOTS)
    while todo:
        module = todo.pop()
        f = module_file(src, module)
        if f is None or f in seen:
            continue
        seen.add(f)
        todo.extend(imports_of(f))
        parts = module.split(".")
        todo.extend(".".join(parts[:i]) for i in range(1, len(parts)))
    return sorted(seen)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="invoice-audit-agent checkout")
    a = ap.parse_args()
    pkg_root = a.source / "backend/src"
    commit = subprocess.check_output(["git", "-C", str(a.source), "rev-parse", "HEAD"], text=True).strip()
    files = [f.relative_to(pkg_root) for f in closure(pkg_root)] + [Path(p) for p in EXTRA]
    if DEST.exists():
        shutil.rmtree(DEST)
    hashes: dict[str, str] = {}
    for rel in files:
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pkg_root / rel, out)
        hashes[str(rel)] = sha256(out)
    RECORD.mkdir(parents=True, exist_ok=True)
    (RECORD / "COMMIT").write_text(commit + "\n")
    (RECORD / "HASHES.json").write_text(json.dumps(hashes, indent=1, sort_keys=True) + "\n")
    shutil.copy2(a.source / "LICENSE", RECORD / "LICENSE")
    print(f"vendored {len(files)} files from {commit}")


if __name__ == "__main__":
    main()
