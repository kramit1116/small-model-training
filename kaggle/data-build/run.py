"""Kaggle kernel: build the training, dev and test data with Tesseract available, and save the data report.

Runs the same command as the session (`python -m smt.build_data`), so the scanned documents are read with OCR here.
Environment overrides (used for the local test): SMT_INPUT (folder holding repo.bundle), SMT_WORK (scratch and output),
SMT_TRAIN_N, SMT_DEV_N.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT = Path(os.environ.get("SMT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("SMT_WORK", "/kaggle/working"))
TRAIN_N = os.environ.get("SMT_TRAIN_N", "4000")
DEV_N = os.environ.get("SMT_DEV_N", "300")


def sh(*cmd: str, cwd: Path | None = None) -> str:
    print("+", " ".join(cmd), flush=True)
    done = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    print(done.stdout[-3000:], done.stderr[-3000:], flush=True)
    if done.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}")
    return done.stdout


bundle = next(iter(glob.glob(str(INPUT / "**" / "repo.bundle"), recursive=True)))
repo = WORK / "repo"
if repo.exists():
    shutil.rmtree(repo)
sh("git", "clone", "-q", bundle, str(repo))
if not shutil.which("tesseract"):
    sh("apt-get", "update", "-q")
    sh("apt-get", "install", "-y", "-q", "tesseract-ocr", "tesseract-ocr-eng")
version = sh("tesseract", "--version").splitlines()[0]
sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[data]", cwd=repo)
out = WORK / "data"
sh(
    sys.executable, "-m", "smt.build_data", "--out", str(out), "--report", str(WORK / "data_report.json"),
    "--train-n", TRAIN_N, "--dev-n", DEV_N, "--workers", str(os.cpu_count() or 1), cwd=repo,
)  # fmt: skip
report = json.loads((WORK / "data_report.json").read_text())
report["kernel"] = {"tesseract": version, "cpus": os.cpu_count(), "python": sys.version.split()[0]}
(WORK / "data_report.json").write_text(json.dumps(report, indent=2))
# the jobs runner keeps files of 3 MB at most: save the hashes of all data files and a small digital sample
for name in ("dev", "test", "test_unseen"):
    lines = (out / f"{name}.jsonl").read_text().splitlines()
    (WORK / f"{name}_head.jsonl").write_text("\n".join(lines[:10]) + "\n")
shutil.rmtree(repo)
print("done", json.dumps(report["records"]))
