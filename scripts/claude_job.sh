#!/usr/bin/env bash
# The `anthropic` job command of the control repo (measure stage): rebuild the test split, check its hash against
# results/data_report.json, then score a Claude model on it with the few-shot base model's prompt.
#   bash scripts/claude_job.sh <model> <usd_per_mtok_in> <usd_per_mtok_out> [fewshot]
# Needs ANTHROPIC_API_KEY and CLAUDE_MAX_USD in the environment (the job gives both). Output: results/claude_test/.
set -euo pipefail
model=$1 usd_in=$2 usd_out=$3 fewshot=${4:-3}
if ! command -v tesseract >/dev/null; then
  sudo apt-get update -q && sudo apt-get install -y -q tesseract-ocr tesseract-ocr-eng
fi
python -m pip install -q -e '.[data]'
# Only the test split is read in full; of the train split only the few-shot examples are read (smt.build_job_data),
# because reading 4,000 invoices does not fit the job's time limit. The test hash is checked against the other systems'.
python -m smt.build_job_data --out data --examples "$fewshot" --workers 4
python - <<'PY'
import hashlib, json
want = json.load(open("results/data_report.json"))["file_sha256"]["test"]
got = hashlib.sha256(open("data/test.jsonl", "rb").read()).hexdigest()
assert got == want, f"test differs from the data the other systems used: {got} != {want}"
PY
python -m smt.claude_eval --records data/test.jsonl --train data/train.jsonl --model "$model" --fewshot "$fewshot" \
  --usd-per-mtok-in "$usd_in" --usd-per-mtok-out "$usd_out" --max-usd "${CLAUDE_MAX_USD:-1}" --out results/claude_test
