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
python -m smt.build_data --out data --report data/report.json --train-n 4000 --dev-n 10 --workers 4
python - <<'PY'
import hashlib, json
# The full train split is built because the examples in the prompt must be the ones the base model saw: which
# documents are scans depends on the split size, so a smaller train split gives different examples.
for name in ("train", "test"):
    want = json.load(open("results/data_report.json"))["file_sha256"][name]
    got = hashlib.sha256(open(f"data/{name}.jsonl", "rb").read()).hexdigest()
    assert got == want, f"{name} differs from the data the other systems used: {got} != {want}"
PY
python -m smt.claude_eval --records data/test.jsonl --train data/train.jsonl --model "$model" --fewshot "$fewshot" \
  --usd-per-mtok-in "$usd_in" --usd-per-mtok-out "$usd_out" --max-usd "${CLAUDE_MAX_USD:-1}" --out results/claude_test
