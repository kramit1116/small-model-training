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

## Done since (M1 part 3, M2)
- Fixed: the `data/` ignore rule hid `vendor/.../gst/data/rates.json` (anchored to `/data/`; file added; hash matches HASHES.json).
- `src/smt/unseen.py`: unseen-identity variant (new names, valid GSTINs with the same state code) and `entity_overlap`; `build_data`
  writes `test_unseen.jsonl` and the overlap in the report. Scans whose OCR text lacks the exact name are not rewritten and are counted
  (local run with OCR: 130 of 150 rewritten, 20 skipped). Finding: the buyer is the same company on every invoice, so buyer name is
  "seen" in 150/150 test records; supplier GSTIN in 90/150 (12-invoice train sample in the local check; the real number comes with the full build).
- `src/smt/evaluate.py` + `score.py`: answers scored with the agent's `_parse`, `build_extraction`, `ReadingScore`; page lines are rebuilt
  from the prompt text (scan confidence fixed at 0.9, one call per invoice, no repair call: differences from the agent's own run).
  Paired bootstrap, `python -m smt.score`.
- `src/smt/baselines.py`: rules baseline. `tests/test_baselines.py` shows it equals the agent's `test-rules.json` digital part (95 invoices,
  every field accuracy). Scanned part not compared (needs Tesseract 5.5.5 as in the agent's run; session has 5.3.4).
- Python 3.11 support (Kaggle): data/evaluate tests run on 3.11 in a venv.
- `build_data --workers N` (threads; `OMP_THREAD_LIMIT=1` so Tesseract does not use up the reader's CPU limit); identical output.
- `kaggle/data-build/` kernel, tested locally from a git bundle with Tesseract (apt installs it; `apt-get update` first).
- `docs/models.md`: Qwen3.5-0.8B (Apache-2.0), revision to be recorded by the first kernel that loads it.

## Next (in this order)
1. Submit `kaggle/data-build` via jobs (job branch in the control repo), collect `data_report.json`; read the real overlap numbers.
2. M3: training code (`smt.train_sft`: TRL SFTTrainer + PEFT, answer-token loss, resume, length report) and a CPU tiny-model path.
   No torch/transformers in the session; try `pip install torch --index-url https://download.pytorch.org/whl/cpu` and a tiny random
   Qwen-like config built locally (Hugging Face is blocked). Check TRL/PEFT versions in the registry, pin them.
3. Kaggle SFT kernel; budget plan from measured tokens/s; then M4 onward as in docs/design.md section 7.

## Known problems
- invoice-audit-agent was at `ready` when vendored (`b2917ab`); if it changes its generator or scoring later, re-run the vendor script,
  commit the new hashes and say why in docs/design.md.

## Done since (M3 part 1, 2026-12-15)
- Kaggle data build collected: `results/data_report.json` (4,000 train, 300 dev, 150 test, 130 unseen-identity; Tesseract 5.3.4, 0 scans skipped).
  Leakage: 0 exact duplicates anywhere, 7 near-duplicate pairs inside train, 0 between train and dev/test. Entity overlap: test supplier
  name seen 150/150, supplier GSTIN 146/150, buyer GSTIN 147/150; the unseen variant has 0 seen identities. So the seen/unseen split matters.
- `src/smt/train_sft.py` (TRL 1.20, PEFT 0.22, transformers 5.27, torch 2.15 installed from PyPI in the session venv): prompt/completion format,
  `completion_only_loss`, length report (share cut), `--tiny` random Qwen2 + tokenizer trained on the data for CPU tests.
  `tests/test_train_sft.py`: resume from the older checkpoint gives the same adapter weights as the uninterrupted run.
- Pin versions in `pyproject.toml` train extras and `docs/models.md` when the Kaggle SFT kernel is written.

## Next
1. Kaggle SFT kernel (`kaggle/sft`): load Qwen3.5-0.8B, record `model_revision`, run a 50-step probe to measure tokens/s and fit the GPU budget,
   then the real run on 3 layouts; evaluate on dev with `smt.evaluate`. Needs generation code (greedy decode + scoring) in `smt.evaluate` for HF models.
2. Check whether Qwen3.5 loads in transformers 5.27 (architecture name) with a config-only test.

## M3 part 2
- `smt.generate` (greedy HF generation with adapter, tested on the tiny CPU model), `kaggle/sft` probe kernel and `configs/kaggle-probe.yaml`.
  The kernel takes data from the output of kernel `smt-data-build` (kernel_sources) and checks its hashes against `results/data_report.json`.
- Finding (config-only check, transformers 5.27): Qwen3.5 is a hybrid; only 1 of every 4 layers has q/k/v/o projections, the others use
  linear attention (`in_proj_qkv`, `out_proj`, ...). The default LoRA targets therefore adapt full-attention layers and all MLPs, not the linear-attention
  layers. Record in design.md section 10 once the probe confirms the layer layout; a rank/target ablation can add the linear-attention projections.
- The kernel was not run locally (needs the model from Hugging Face). Its first real run is the test: submit it, read steps.json.

## Probe run 1 (2026-12-15)
- Model revision pinned from the run: Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17. Data hashes in the kernel matched data_report.json.
- Kaggle env: torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, trl 1.20.0, datasets 4.8.5, accelerate 1.15.0.
- Failure: PEFT 0.21.2 raised ImportError on Kaggle's torchao 0.10.0 (needs >0.16). Kernel now uninstalls torchao; resubmitted (job branch claude/job-small-model-training-6).
- Next: collect, read steps.json, probe_speed.json, dev_probe_score.json; fix loading and LoRA targets; plan the GPU budget; real SFT.

## Probe collected (2026-12-15)
- The probe ran: 40 steps, loss 0.38 at step 5 to 0.0095 at step 40, 0.86 samples/s on one T4. Dev slice of 100 (banner layout, unseen at train time): valid output 67%,
  fully correct 59% (CI 50-69%), mean field accuracy 0.63; line precision 0.93 but recall 0.64 (lines the page does not contain, or lines the model skipped). Raw files in
  `results/probe_2026-12-15/`. 500 samples for one epoch is a small run: no conclusion about the method yet.
- Qwen3.5 loads and trains; the LoRA targets as configured (q/k/v/o, gate/up/down) were accepted by PEFT. Not yet checked: which of the 24 layers actually matched
  (the hybrid linear-attention layers have other projection names), so `docs/design.md` section 10 still has that question open.
- GPU plan in `docs/budget.md`. Next: run `kaggle/run` (config `configs/sft-r16-n2000-s1.yaml`, dev + test + unseen), then M4 prompted baselines.

## First full SFT run collected (2026-12-15)
- Kernel smt-run, config `sft-r16-n2000-s1` (LoRA r16, 2000 training invoices, seed 1), one T4: training 4743 s, generation 890 s dev / 441 s test / 416 s unseen.
  Data hashes matched. Raw files: `results/sft-r16-n2000-s1_2026-12-15/` (scores, answers, loss curve, config, versions).
- Dev (300 invoices, held-out training layout): valid output 100%, fully correct 239/300 = 79.7%, line F1 0.905.
- Test (150 invoices, two layouts never seen in training): valid output 46.7%, fully correct 8/150 = 5.3% (CI 2-9%), line recall 0.44.
- Test with unseen identities (130): valid 44.6%, fully correct 1/130.
- Reading: the model does not generalise to unseen layouts. On a failing test invoice it copies page surface forms ("M/s ...", "10.10.2025",
  "29 Karnataka") instead of the canonical form, and it drops lines and the tax fields. This is a real, bad result and goes into the README as is;
  it is not a bug in scoring (dev scores with the same code). Possible causes to test in ablations: only 3 training layouts, too many epochs on a
  tiny loss (loss 0.004), LoRA targets not reaching the linear-attention layers.
- Still pending: M4 prompted baselines (zero-shot/few-shot) and ablations per `docs/budget.md`; README numbers.

## Zero-shot baseline collected (2026-12-15)
- Kernel smt-run, base Qwen3.5-0.8B, no adapter, no training, dev 300 + test 150, one T4 (generation 1,327 s dev, 670 s test).
  Raw: `results/zeroshot_2026-12-15/`.
- Result: valid output 0/300 dev and 0/150 test, fully correct 0, so the baseline is 0% on every metric. Reading: all 300 dev answers start
  with a markdown code fence and use the model's own field names (`supplier`, `buyer`, `lines[].taxes`), not the target schema, and 77 of 300
  contain a repeated nested `taxes` structure that runs to the token limit (about 500 generated tokens each). So zero-shot fails on format, not
  only on extraction. This says the fine-tuning is what teaches the schema; it does NOT say what a well-prompted base model could do. A
  few-shot baseline with an explicit schema in the prompt is still pending and is the fair comparison.
- Next: few-shot baseline (3 training-layout examples, schema in the prompt), then the test-failure investigation and ablations from docs/budget.md.

## Why the SFT model fails on test (analysis of the saved answers, no new run, 2026-12-15)
From `results/sft-r16-n2000-s1_2026-12-15/answers_test.jsonl` and `score_test.json` (150 invoices, two layouts unseen in training):
- 80 of 150 answers are scored invalid, but all 80 parse as JSON. (A first guess, that they lacked `quantity`, was tested and is wrong: filling
  `quantity` from the truth leaves validity at 46.7%.) The real cause, found by running the agent's `_parse` on each answer: the target writes
  the tax `kind` as IGST/CGST/SGST, and `_parse` turns the kind into a field name (`<kind>_rate`), so any other label is rejected.
  The model wrote the printed label instead: among the 80 invalid answers, kinds are 'Integrated Tax' 55, 'IGST' (but with another
  extra key) 12, 'Central Tax' 6, 'State Tax' 6, 'Integrated Tax 18%' 6; 12 also add a line key `gstin`, 1 `stock_number`, 1 `stock_quantity`.
  By layout: letterhead 67 of 75 invalid, counterfoil 13 of 75. So the layout `letterhead` prints 'Integrated Tax' and the model
  never learned to map it to IGST. This is a label-normalisation failure on an unseen layout. A JSON-schema grammar with an enum for `kind` and
  a closed set of line keys would remove the invalid outputs (not run, no number claimed).
- Among the 70 valid test answers, fields that are wrong: invoice_date 54, buyer_gstin 17, line.gst_rate 10, buyer_name 6, line.unit 5,
  grand_total 5; only 8 are fully correct. invoice_date is wrong in 54 of 70: the model copies the printed form ("10.10.2025") where the
  target uses the canonical form of the training layouts. This is the surface-form copying noted before.
- Reading: generalisation across layouts is limited by having only 3 training layouts, and the invalid and date failures are format
  problems, which more layout variety or constrained decoding may fix. Neither is tested yet.
- Next experiments, in order of cost: (1) score the test answers with the schema relaxed for `quantity` only to see how much of the gap is
  that one key (CPU, no GPU); (2) a constrained-decoding rerun of test with the existing adapter (about 11 min of generation); (3) a
  training run with a fourth layout (the dev layout `banner` moved into training, dev replaced by a held-out slice of test-like layouts, which
  changes the protocol and must be written in design.md); (4) the few-shot baseline with the schema in the prompt.

## Few-shot baseline submitted (2026-12-15)
- `smt.generate --fewshot 3 --train train.jsonl`: system prompt = the reader's rules + the JSON schema + "kind is exactly CGST, SGST or IGST";
  three training examples (one per layout, first of each) as chat turns. Kernel `smt-run` with job.json `baseline: true, fewshot: 3`, dev first 100, test 150, batch 4.
  Submitted via control branch claude/job-small-model-training-17. Collect as -18 or higher; save to `results/fewshot3_<date>/`.
- Still pending after that: constrained-decoding rerun (needs the adapter: retrain, job.json baseline false), train-layout experiment, ablations, DPO, interview notes, CI on claude/ci.

## Few-shot baseline collected (2026-12-15)
- Kernel smt-run (job branch -17, collected on -18), base model with no adapter, `--fewshot 3`, dev first 100, test 150, one T4
  (generation 477 s dev, 683 s test). Raw: `results/fewshot3_2026-12-15/`. (The score files are named `sft-r16-n2000-s1-fewshot3-*` only because
  the config name was reused; `steps.json` and job.json show `baseline: true`, no adapter.)
- Dev: valid 99%, fully correct 51/100 (41 to 61), mean field accuracy 0.911, line F1 0.927. Test: valid 99.3%, fully correct 19/150
  (12.7%, 7 to 19), mean field accuracy 0.862, line F1 0.863.
- Weak fields: tax rate fields 0% (the model answers null), test `round_off` 19.5%, `cgst_amount` 38%, `grand_total` 54.7%, `buyer_gstin` 80%.
- Reading: on unseen layouts the prompted 0.8B base model beats the SFT adapter (12.7% vs 5.3%), mostly because it follows the schema
  (valid 99% vs 46.7%). The comparison is only on dev's first 100 and test; no ablation shows yet that more layouts or constrained decoding
  would reverse this. Reported as is.
- Next: train-layout experiment (add a fourth layout to training; protocol change goes in design.md), data-size and rank ablations,
  seeds, DPO, CI on claude/ci, interview notes in the control repo.

## Rank ablation submitted (2026-12-15)
- `kaggle/run/run.py` now takes `"configs": [...]` in job.json: several runs in one kernel session, each in `out/<name>/`, steps keyed
  `<name>:<step>`. Job: LoRA rank 8 and rank 32 at 2,000 invoices, 2 epochs, seed 1 (same data, same schedule as the main r16 run),
  dev 300 + test 150, batch 8. Expected about 3.3 h on one T4 (docs/budget.md). Rank 16 is the existing main run.
- After this: data-size runs (n500, n1000 configs exist), then seeds 2 and 3 of the main config, then DPO.

## Rank ablation collected (2026-12-16)
- Kernel smt-run (job branch -19, collected on -20): LoRA r8 and r32, 2,000 invoices, 2 epochs, seed 1, dev 300, test 150, one T4. Train 4,987 s (r8) and 4,928 s (r32), generation 970 s dev and 480 s test each. Raw: `results/sft-r8-n2000-s1_2026-12-15/`, `results/sft-r32-n2000-s1_2026-12-15/` (the checkpoints in the kernel output are not kept).
- Dev fully correct: r8 212/300, r16 239, r32 235. Test fully correct: r8 2/150 (valid 78%), r16 8 (46.7%), r32 0 (46%). Mean field accuracy on test: r8 0.663, r16 0.428, r32 0.307. Non-monotonic in rank, one seed: reported as not telling rank apart. The r8 valid-output gain on test is the only visible difference.
- Next: n500 and n1000 runs (configs exist), seeds 2 and 3 of the main config, DPO, CI on claude/ci.

## Data-size runs submitted (2026-12-16)
- Kernel smt-run, job branch -21: r16 with 500 and 1,000 invoices (configs/sft-r16-n500-s1.yaml, n1000), 2 epochs, seed 1, dev 300, test 150. Expected about 2.5 h on one T4. Collect as -22; save to `results/sft-r16-n500-s1_<date>/` and `n1000`, add README rows.
- After this: seeds 2 and 3 of the main config, DPO, CI on claude/ci.

## Data-size runs collected (2026-12-16)
- Kernel smt-run (job -21, collected on -22): r16, 500 and 1,000 invoices, 2 epochs, seed 1, dev 300, test 150, one T4. Train 1,246 s (n500) and 2,379 s (n1000). Raw: `results/sft-r16-n500-s1_2026-12-16/`, `results/sft-r16-n1000-s1_2026-12-16/`.
- Dev fully correct 182/300 (n500, valid 76.3%), 225/300 (n1000), 239 (n2000). Test fully correct 0, 1, 8 of 150; valid 14.0%, 52.7%, 46.7%. README rows and note added.
- Next: seeds 2 and 3 of the main config (r16, n2000), then DPO, CI on claude/ci, interview notes.

## Seeds 2 and 3 submitted (2026-12-16)
- Kernel smt-run, control job branch -23: r16, 2,000 invoices, seeds 2 and 3 (data.seed stays 1, so same train/dev/test records; only the training seed changes). Dev 300, test 150. Expected about 3.7 h on one T4. Collect as -24; save to `results/sft-r16-n2000-s2_<date>/` and `s3`, report mean and spread of the 3 seeds in the README.
- After this: DPO, CI on claude/ci, interview notes.

## Seeds 2 and 3 collected (2026-12-16)
- Kernel smt-run (job -23, collected on -24): r16, 2,000 invoices, seeds 2 and 3. Raw: `results/sft-r16-n2000-s2_2026-12-16/`, `s3`. Dev fully correct 222 and 238 of 300; test 7 and 0 of 150 (valid 76.7% and 60.7%). README has the 3-seed mean and spread; seed noise on test is large, so earlier rank/data-size test differences are not effects.
- Next: DPO, CI on claude/ci, interview notes in the control repo.

## DPO implemented and submitted (2026-12-16)
- `smt.pairs` (pairs from sampled answers, on-policy share reported), `smt.generate --samples/--pre-adapter`, `smt.train_dpo` (SFT adapter merged, new LoRA on top, reference = SFT model), kernel stage in `kaggle/run/run.py` evaluating SFT and SFT+DPO in the same session (`out/sft/`, `out/dpo/`). 66 tests pass on a tiny random model; the real-size path is untested until the kernel runs.
- Job: config `sft-dpo-r16-n2000-s1` (SFT seed 1 again, 300 invoices x 4 samples, beta 0.1, lr 5e-5, one run). Expected about 3.5 h on one T4. Seeds 2 and 3 of DPO only if time allows.

## DPO round 1 collected: no-op (2026-12-17)
- Kernel smt-run (job -25, collected on -26). 38 pairs, on-policy share 7.9%; DPO grad_norm nan, loss 0.6931 for all 5 steps (fp16), so the SFT+DPO answers equal the SFT answers. Raw in `results/sft-dpo-r16-n2000-s1_round1_2026-12-17/`.
- Fixed: DPO in fp32, `assert_finite` stops the run, config now 8 samples at temperature 1.0. Round 2 submitted (about 4.5 h).
- Next: collect round 2, README rows, CI on claude/ci, interview notes, stage review.

## DPO round 2 crashed, round 3 submitted (2026-12-18)
- Round 2 (job -27, collected on -28): SFT, sampling and pairs ran (62 pairs, 43.6% on-policy), DPO then crashed with a bf16 GEMM error on the T4 (TRL 1.20 enables bf16 when fp16 is off). Raw in `results/sft-dpo-r16-n2000-s1_round2_failed_2026-12-18/`.
- Fixed with `bf16=False` plus a regression test; 68 tests pass. Whole run repeats (about 4.5 h).
- Next: collect round 3, README rows, CI on claude/ci, interview notes, stage review.

## DPO round 3 collected (2026-12-19)
- Kernel smt-run (job -34, collected on -35). 65 pairs, 43.1% on-policy, DPO 9 steps, grad_norm finite, loss 0.693 to 0.569. Raw in `results/sft-dpo-r16-n2000-s1_round3_2026-12-19/`.
- Result: DPO worse than SFT. Dev 238 vs 244 of 300; test valid 85.3% vs 99.3%, mean field accuracy 0.790 vs 0.888, fully correct 18 vs 20 of 150. Reported plainly in the README.
- Next: CI on claude/ci, interview notes (DPO answers) in the control repo, stage review.

## CI green, handed to review (2026-12-19)
- CI run 50459625915 on claude/ci at 6bf4b69 passed (make check: ruff, mypy, 57 fast tests). Three slow tests (full test split, about 5 min) run with `make test-all`, not in CI.
- DPO round 3 is a negative single-seed result. Seeds 2 and 3 of DPO were not run. Next: review stage.

## Review fixes (2026-12-19)
- R1: README rewritten: same-seed difference disclosed (no longer called seed noise), paired bootstrap of every SFT run against few-shot saved in `results/paired_vs_fewshot_test_2026-12-19/`; kernel runs now write `hardware.json`. Cause still unknown; not resolved without a GPU run.
- R2: prompt difference disclosed in the README; running adapters with the few-shot prompt not done (needs GPU).
- R3: rules row, time and cost table (`scripts/cost_report.py`), "Not done" list and design.md section 11 added. Large-model comparison, release and demo remain undone and are stated.
- R4: slow baseline test filters to digital records; passes with Tesseract (3 min).
- R5: DPO digest guard and finite check before saving; tests in `tests/test_dpo_guard.py`.
- R6: `train_speed.json` written by `smt.train_sft` from the closing log entry; old folders keep `[]`.
- R7: README nits fixed.
- Next: recheck.

## Measure finished (2026-12-19)
- Check run (control job -36, collected on -38): generation is deterministic; a fourth seed-1 training again differs (87.3% valid, 21/150); schema prompt gives 100% valid but 13/150 fully correct. Raw in `results/sft-r16-n2000-s1_check_run_2026-12-19/`. README pending items cleared. Cause of the same-seed difference still unknown.
- Next: recheck/final per RUNBOOK.

## Fix round 3 (2026-12-20)
- F1: test now reads kaggle/run/job.json; pytest pythonpath includes the repo root. `make check` passes (68 passed, 5 skipped).
- F2: README has an architecture diagram of what was built; design.md marks undone boxes.
- F3: pending section replaced, seed table moved under Results.
