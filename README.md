# small-model-training

When does a small fine-tuned model beat a large prompted one? This repo fine-tunes Qwen3.5-0.8B with LoRA to read GST
invoices into a fixed JSON schema, and measures it honestly on layouts it has never seen. The data is synthetic and generated
by the generator of the sibling project `invoice-audit-agent`.

**Status: work in progress. The first results are bad on unseen layouts and are reported as they are.** Rank, data-size and seed runs are in;
preference tuning and the quantized release are not done.

## Results so far

All numbers come from `results/`, produced by Kaggle T4 kernels (`kaggle/run`) and scored with `python -m smt.score`.
Data is synthetic. Table rows are one training run each (seed 1) unless the seed table says otherwise. Intervals are 95% bootstrap.

| System | Split | Invoices | Valid output | Fully correct | Line F1 |
|---|---|---|---|---|---|
| Base model, zero-shot | dev (layout `banner`) | 300 | 0% | 0 | 0 |
| Base model, zero-shot | test (2 unseen layouts) | 150 | 0% | 0 | 0 |
| Base model, few-shot (3 examples + schema in prompt) | dev, first 100 of 300 | 100 | 99% | 51.0% (41 to 61) | 0.927 |
| Base model, few-shot (3 examples + schema in prompt) | test (2 unseen layouts) | 150 | 99.3% | 12.7% (7 to 19) | 0.863 |
| SFT, LoRA r16, 2,000 invoices, 2 epochs | dev (layout `banner`, not trained on) | 300 | 100% | 79.7% (75 to 84) | 0.905 |
| SFT, same adapter | test (2 unseen layouts) | 150 | 46.7% | 5.3% (2 to 9) | 0.593 |
| SFT, same adapter | test with unseen supplier and buyer identities | 130 | 44.6% | 0.8% (0 to 2) | 0.539 |
| SFT, LoRA r8, otherwise as r16 | dev (layout `banner`) | 300 | 100% | 70.7% (65.7 to 75.7) | 0.892 |
| SFT, LoRA r8 | test (2 unseen layouts) | 150 | 78.0% | 1.3% (0 to 3.3) | 0.429 |
| SFT, LoRA r32, otherwise as r16 | dev (layout `banner`) | 300 | 100% | 78.3% (73.7 to 83.0) | 0.911 |
| SFT, LoRA r32 | test (2 unseen layouts) | 150 | 46.0% | 0% (0 to 0) | 0.589 |
| SFT, LoRA r16, 500 invoices, otherwise as r16 | dev (layout `banner`) | 300 | 76.3% | 60.7% (55.0 to 66.0) | 0.767 |
| SFT, 500 invoices | test (2 unseen layouts) | 150 | 14.0% | 0% (0 to 0) | 0.0 |
| SFT, LoRA r16, 1,000 invoices, otherwise as r16 | dev (layout `banner`) | 300 | 100% | 75.0% (70.0 to 79.7) | 0.904 |
| SFT, 1,000 invoices | test (2 unseen layouts) | 150 | 52.7% | 0.7% (0 to 2.0) | 0.052 |

Rank ablation (`results/sft-r8-n2000-s1_2026-12-15/`, `results/sft-r32-n2000-s1_2026-12-15/`; same 2,000 invoices, schedule and seed 1 as r16, one run
each): on dev the three ranks are within about 9 points of each other (70.7%, 79.7%, 78.3% fully correct for r8, r16, r32), with r8 lowest. On the unseen test
layouts every rank is bad (1.3%, 5.3%, 0% fully correct) and the numbers do not order by rank: r8 gives more valid output (78% against 46% and 46%),
which is the only visible difference, and it comes with low field accuracy on the valid answers as well. With one seed per rank this does not show that rank
matters; it shows rank is not what limits unseen-layout accuracy here. The seeds needed to separate the ranks have not been run.

Data-size ablation (`results/sft-r16-n500-s1_2026-12-16/`, `results/sft-r16-n1000-s1_2026-12-16/`; rank 16, 2 epochs, seed 1, one run each, so 500 and
1,000 invoices mean fewer optimizer steps as well as less data): on dev, valid output rises from 76.3% (500) to 100% (1,000 and 2,000) and fully correct
from 60.7% to 75.0% to 79.7%. The step from 1,000 to 2,000 invoices is within the intervals' reach (70.0 to 79.7 against 75 to 84). On the unseen test layouts
more data does not help in any way these runs can show: fully correct is 0, 1 and 8 of 150, and valid output is 14.0%, 52.7% and 46.7%, not ordered by size.
So data size buys in-layout accuracy, but with three training layouts it does not buy layout generalisation. Line F1 on test is near 0 for 500 and 1,000 mostly
because few answers are valid. One seed each: no claim about the shape of the curve.

How to read this:

- Zero-shot is 0% because the base model answers in its own schema inside a markdown fence, and in 77 of 300 dev answers it falls into
  a repeated nested `taxes` structure until the token limit. It shows the fine-tuning teaches the format. It does not show what a
  well-prompted base model can do: that is the few-shot rows.
- Few-shot (`results/fewshot3_2026-12-15/`, no adapter, three training invoices as chat turns, schema in the system prompt) gets valid
  output 99% and is better than the fine-tuned adapter on the unseen test layouts (12.7% against 5.3% fully correct, and 99% against
  46.7% valid), while the adapter is better on dev (79.7% against 51.0%; the few-shot dev rows are only the first 100 invoices, so
  the two dev rows are not on identical invoices). The few-shot model never fills the tax rate fields (`cgst_rate`, `igst_rate`,
  `line.gst_rate` are 0% on dev: it answers `null`), and on test `round_off` is right in 19.5% and `grand_total` in 54.7%. So on this
  task, with this small training set, the honest answer so far is that the fine-tuned model does not beat a prompted base model on new
  layouts. The base model is the same 0.8B model; a large prompted model has not been run.
- The fine-tuned model reads a layout it was not trained on well (dev), but the test layouts are the real generalisation check and it
  mostly fails there. Reasons found in the saved answers (`docs/progress.md`): on the `letterhead` layout it writes the printed tax
  label ("Integrated Tax") where the schema wants `IGST`, which the agent's parser rejects (67 of 75 invalid); among answers that are
  valid, the invoice date is wrong in 54 of 70. Only three layouts were in training. Whether constrained decoding or more layouts fix
  this is untested.
- The adapter and weights are not in the repo. The numbers can be recomputed from the answers files with `python -m smt.score`.

## What is here

- `src/smt/`: data building (`build_data`, `data`, `leakage`, `unseen`), SFT with TRL and PEFT (`train_sft`), generation (`generate`),
  scoring (`evaluate`, `score`), configuration (`config`).
- `vendor/`: the generator and scorer of `invoice-audit-agent`, pinned by hash (`scripts/vendor_invoice_audit.py`, tested).
- `kaggle/`: kernels for data build, the SFT probe, and the train-and-evaluate run. GPU work runs on Kaggle, not here.
- `docs/design.md` (question, choices, rejected options, what failed), `docs/budget.md` (measured GPU budget), `docs/models.md`,
  `docs/progress.md` (dated log with every result and its reading).

## Quickstart

```
pip install -e '.[dev,data]'      # needs tesseract for the scanned-page path
make check                        # ruff, mypy, fast pytest (CPU, a tiny random model stands in for Qwen)
make test-all                     # adds the two slow tests that build the full test split (about 5 minutes)
python -m smt.score --records <test_records.jsonl> --answers results/sft-r16-n2000-s1_2026-12-15/answers_test.jsonl \
    --name sft --out /tmp/score_test.json
```

The records file is produced by the data kernel (`kaggle/data-build`), which needs Tesseract and the vendored generator.
Seeds (`results/sft-r16-n2000-s1_2026-12-15/`, `results/sft-r16-n2000-s2_2026-12-16/`, `results/sft-r16-n2000-s3_2026-12-16/`; r16, 2,000 invoices,
same records, only the training seed changes; dev 300, test 150). Mean over 3 seeds, with the lowest and highest seed in brackets:

| Split | Valid output | Fully correct | Line F1 | Mean field accuracy |
|---|---|---|---|---|
| dev (layout `banner`) | 99.9% (99.7 to 100) | 77.7% (74.0 to 79.7) | 0.903 (0.893 to 0.912) | 0.990 (0.989 to 0.993) |
| test (2 unseen layouts) | 61.4% (46.7 to 76.7) | 3.3% (0 to 5.3) | 0.651 (0.589 to 0.770) | 0.525 (0.428 to 0.666) |

Per seed, fully correct on dev: 239, 222, 238 of 300; on test: 8, 7, 0 of 150. Three seeds are enough to see the spread, not to put an
interval on the mean. Dev is stable across seeds; on unseen layouts the seeds differ by up to 30 points in valid output, so the earlier
single-seed rank and data-size differences on test (a few points) are inside this seed noise and should not be read as effects.

Training needs `pip install -e '.[train]'` and a GPU; the settings that produced the table are in
`results/sft-r16-n2000-s1_2026-12-15/config.yaml` and `versions.json`.

## Preference tuning, round 1: did nothing

`results/sft-dpo-r16-n2000-s1_round1_2026-12-17/`. SFT (r16, 2,000 invoices, seed 1) then DPO on 300 training invoices x 4 samples at temperature 0.8.
Only 38 preference pairs came out (231 of 300 invoices were answered correctly in all four samples; on-policy share of the pairs 7.9%).
DPO logged `grad_norm` nan and loss 0.6931 at every one of its 5 steps: under fp16 no update was applied, so SFT+DPO is the SFT adapter and its answers are byte-identical
to it (dev 245/300, test 20/150, valid 100% for both). This is not a result about DPO; it is a bug (fixed: fp32 and a check that stops the run on non-finite gradients).
Side note: retraining SFT with seed 1 gave 20/150 on test here and 8/150 in the earlier seed-1 run, the same spread seen across seeds above.
Round 2 crashed (bf16 error on the T4, `results/sft-dpo-r16-n2000-s1_round2_failed_2026-12-18/`); round 3 below is the first real DPO result.

## Preference tuning, round 3: DPO did not help

`results/sft-dpo-r16-n2000-s1_round3_2026-12-19/`. One run, one seed, one T4. SFT (r16, 2,000 invoices, seed 1, retrained in the same session), then 8 samples at
temperature 1.0 for 300 training invoices, then DPO (beta 0.1, lr 5e-5, new LoRA on the merged SFT model, reference = SFT). 205 of 300 invoices were answered correctly in
all samples; 65 preference pairs came out, 43.1% on-policy (the rejected answer is a real model mistake), 21.5% with an invalid rejected answer. DPO ran 9 steps in 385 s; grad_norm
was finite at every step and the loss fell from 0.693 to 0.569, so unlike round 1 the weights did change.

| Model | Split | Valid output | Fully correct | Mean field accuracy (95% CI) |
|---|---|---|---|---|
| SFT | dev | 100% | 244/300 | 0.9945 (0.9924 to 0.9964) |
| SFT+DPO | dev | 100% | 238/300 | 0.9937 (0.9914 to 0.9957) |
| SFT | test (2 unseen layouts) | 99.3% | 20/150 | 0.888 (0.867 to 0.905) |
| SFT+DPO | test (2 unseen layouts) | 85.3% | 18/150 | 0.790 (0.735 to 0.842) |

On the test layouts DPO lowered valid output by 14 points and mean field accuracy by about 10 points (the intervals do not overlap), and it did not raise the fully-correct
count. It fixed one field (`line.gst_rate`, 0.31 to 0.78) and broke others (totals, GSTINs, invoice number). On dev it is a small loss. So with 65 pairs and this setting,
preference tuning on its own mistakes made the model worse on unseen layouts. Not tested: more pairs, lower learning rate, other seeds. Note also that this SFT run
scored far better on test (valid 99.3%) than the three seeds above (46.7 to 76.7%), which again shows how large the seed noise is on unseen layouts; the SFT vs SFT+DPO
comparison is within one session and one seed, so it is a paired but single comparison.

## Limitations

- Synthetic invoices from one generator with a fixed list of suppliers: supplier names and GSTINs repeat across splits (the unseen-identity
  variant exists to show this).
- One training run per table row; three seeds exist only for r16 with 2,000 invoices. Preference tuning: round 1 was a no-op (bug), round 2 crashed, round 3 is a single run (one seed) and DPO did not help.
- Test layouts differ from training layouts by design; the failures there are the main finding so far.
- No model is released.

MIT licence, Amit Kumar Verma.
