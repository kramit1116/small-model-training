# Progress

## Done
- Design (docs/design.md).
- M0: package `smt`, pyproject, ruff/mypy (strict)/pytest via `make check`, validated run configs (`src/smt/config.py`,
  `configs/`), resumable run directory with manifest (`src/smt/rundir.py`). Tests in `tests/test_config.py`, `tests/test_rundir.py`.
- M1 part 1 (vendoring): `scripts/vendor_invoice_audit.py` copies the 43 files the generator, document layer, schema and scorer
  need from invoice-audit-agent `b2917ab` (its `claude/build-finish` head when it was `ready`) into `vendor/invoice_audit_src/`;
  `vendor/invoice_audit/{COMMIT,HASHES.json,LICENSE}` record it. `tests/test_vendor.py` checks hashes, completeness (every module
  imports), layout names, determinism of the generator. `pyproject` puts `vendor/invoice_audit_src` on pytest's path.

## Facts learned for M1 (so the next run does not rediscover them)
- Layout groups in the generator: train = `ledger`, `modern`, `typewriter`; dev = `banner` (already its own group); test =
  `letterhead`, `counterfoil`. So the design's "three training layouts plus held-out dev layout" needs no new code.
- The agent's fixed splits are `synth.dataset.PLANS`: train 300 seed 11, dev 60 seed 22, **test 150 seed 33**. Own training
  data must use `Plan(split="train", count=N, seed=<mine>)` with seeds that are not 11/22/33; the test split is regenerated with
  `PLANS["test"]` and checked against `results/test-rules.json` in invoice-audit-agent (ids `test-0001`..`test-0150`, layout and
  `scanned` flag per id) instead of a copied file.
- Scanned documents (about 40% of a plan) need Tesseract for the model's input text: it is **not installed in this session**
  (`which tesseract` is empty), so a session-side data build can only do digital PDFs (`scan_share=0.0`); the full build with OCR
  runs in the Kaggle kernel (the agent's test results used tesseract 5.3.4). Compare a hash of a few digital samples between
  session and Kaggle.
- The model's input text and prompt: `invoice_audit.extraction.model_reader` (`SYSTEM`, `SCHEMA`, `PROMPT_VERSION` "3", text built
  from `documents.layout.Line`s with " | " between columns); the schema lists taxes as a list (`build.py` / `Extraction`). Scoring:
  `invoice_audit.evals.scoring`. The data builder must reuse these, not re-implement them.
- No torch/transformers/peft in the session: training code can only be tested on a tiny CPU path if those are installed from the
  package index; check before relying on it (`pip download` works in the session, Hugging Face is blocked).

## Next (in this order)
1. M1 data builder `src/smt/data.py`: generate train (nested prefixes 500/1000/2000/4000), dev (300, `banner`), test (PLANS["test"]);
   text per sample via the vendored document layer; targets as compact JSON in the agent's schema; JSONL with layout, seed and hashes.
2. Dedup (exact + MinHash) and leakage report (`results/data_report.json`), unseen-identity test variant, test-split check
   against the agent's result ids.
3. M2 evaluation harness using the vendored scorer; rules baseline must equal the agent's `test-rules.json`.
4. Then M3 onward as in docs/design.md section 7. Models and revisions: check on the official model pages first (HF is blocked in the
   session; write them to `docs/models.md` from a Kaggle run or from the model page if reachable).

## Known problems
- invoice-audit-agent was at `ready` when vendored (`b2917ab`); if it changes its generator or scoring later, re-run the vendor script,
  commit the new hashes and say why in docs/design.md.
