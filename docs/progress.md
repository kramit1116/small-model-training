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

## Done since (M1 part 2)
- `src/smt/data.py`: records built with the agent's generator, `read_document`, `document_prompt` and schema; `answer_text` is the
  inverse of the agent's `_parse` (round-trip test). `src/smt/vendor.py` puts the vendored modules on `sys.path` and `PYTHONPATH`
  (the document reader runs as a subprocess).
- `src/smt/leakage.py`: exact and MinHash near-duplicate counts, layout and shared-document asserts. The test split is checked
  against `vendor/invoice_audit/test_split_ids.json` (ids, layouts, scan flags from the agent's `results/test-rules.json`).
- `src/smt/build_data.py`: `python -m smt.build_data --out data/v1` writes train (nested 500/1000/2000/4000), dev, test JSONL, file
  hashes and `results/data_report.json`. `--scan-share` only changes train and dev; the test plan is never altered.
  A local run took 1m47 for 60 + 20 + 150 invoices (about 0.5 s each, mostly the document-reader subprocess), so the full 4,000 +
  300 + 150 build takes about 40 minutes and belongs in the Kaggle kernel (with Tesseract).

## Next (in this order)
1. Unseen-identity test variant (replace supplier/buyer names and GSTINs with unseen valid ones; the generator draws suppliers from a
   fixed list in `synth/catalogue.py` / `world.py`) and the "fields that never repeat" scoring split; entity overlap counts in the report.
2. M2 evaluation harness using the vendored scorer (`invoice_audit.evals.scoring`); the rules baseline must equal the agent's
   `results/test-rules.json` (compare numbers); a CPU tiny-model smoke path.
3. A Kaggle data kernel (Tesseract available) that runs `smt.build_data` and saves `data_report.json`; submit through `jobs/`
   (see the control repo's jobs/README.md; kernel files in `kaggle/`), then collect.
4. M3 onward as in docs/design.md section 7. Base model and revision: check on the official model page (HF is blocked in the session),
   write `docs/models.md`. No torch/transformers/peft in the session yet.

## Known problems
- invoice-audit-agent was at `ready` when vendored (`b2917ab`); if it changes its generator or scoring later, re-run the vendor script,
  commit the new hashes and say why in docs/design.md.
