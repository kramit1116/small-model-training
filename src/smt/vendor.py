"""Make the vendored invoice-audit-agent modules importable, here and in the child processes that read documents.

`read_document` runs `python -m invoice_audit.documents.reader` as a subprocess (it limits time and memory for hostile
files), and a subprocess only sees the vendored copy through PYTHONPATH.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

VENDOR_SRC = Path(__file__).resolve().parents[2] / "vendor" / "invoice_audit_src"


def ensure() -> None:
    p = str(VENDOR_SRC)
    if p not in sys.path:
        sys.path.insert(0, p)
    parts = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
    if p not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([p, *parts])


ensure()
