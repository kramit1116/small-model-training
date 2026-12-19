# small-model-training

When does a small fine-tuned model beat a large prompted one? This repo fine-tunes Qwen3.5-0.8B with LoRA to read GST
invoices into a fixed JSON schema, and measures it honestly on layouts it has never seen. The data is synthetic and generated
by the generator of the sibling project `invoice-audit-agent`.

**Status: measured, with gaps stated under "Not done". On unseen layouts the fine-tuned model is at best level with a prompted base model, and
that result depends on a run-to-run difference that is not explained (see "The same configuration gave very different test results").**

## Results so far

All numbers come from `results/`, produced by Kaggle T4 kernels (`kaggle/run`) and scored with `python -m smt.score`.
Data is synthetic. Table rows are one training run each (seed 1) unless the seed table says otherwise. Intervals are 95% bootstrap.

| System | Split | Invoices | Valid output | Fully correct | Line F1 |
|---|---|---|---|---|---|
| Base model, zero-shot | dev (layout `banner`) | 300 | 0% | 0 | 0 |
| Base model, zero-shot | test (2 unseen layouts) | 150 | 0% | 0 | 0 |
| Base model, few-shot (3 examples + schema in prompt) | dev, first 100 of 300 | 100 | 99% | 51.0% (41 to 61) | 0.927 |
| Base model, few-shot (3 examples + schema in prompt) | test (2 unseen layouts) | 150 | 99.3% | 12.7% (7 to 19) | 0.863 |
| Claude Sonnet 5.5, few-shot (same prompt and examples), no training | test (2 unseen layouts) | 150 | 98.7% | 87.3% (82 to 92) | 0.978 |
| Rules reader of `invoice-audit-agent` (no model) | test (2 unseen layouts) | 150 | 100% | 0% (0 to 0) | 0.0 |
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

The rules row is `results/rules_test_2026-12-19.json` (`python -m smt.score --rules`): the agent's regex reader returns a well-formed answer for every invoice
and gets no invoice fully right on these layouts; its mean field accuracy is 0.204 (0.186 to 0.222), against 0.862 for few-shot. It is a floor, not a competitor.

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
  `line.gst_rate` are 0% on dev: it answers `null`), and on test `round_off` is right in 19.5% and `grand_total` in 54.7%. The few-shot
  system prompt also states the schema and says `kind` is exactly CGST, SGST or IGST whatever label the page prints; the SFT adapters were run with the
  agent's plain system prompt, which says nothing about it. So the few-shot and SFT test rows are **not the same prompt**, and the rule in the
  few-shot prompt is the one that fixes the SFT model's main failure below. Running the adapters with the few-shot system prompt (generation only)
  was not done; it would remove this confound. The base model is the same 0.8B model; a large prompted model has not been run (see "Not done").
- The fine-tuned model reads a layout it was not trained on well (dev), but the test layouts are the real generalisation check and it
  mostly fails there. Reasons found in the saved answers (`docs/progress.md`; this is the 12-15 run, see the next section): on the `letterhead` layout it writes the printed tax
  label ("Integrated Tax") where the schema wants `IGST`, which the agent's parser rejects (67 of 75 invalid); among answers that are
  valid, the invoice date is wrong in 54 of 70. Only three layouts were in training. Whether constrained decoding or more layouts fix
  this is untested.
- The adapter and weights are not in the repo. The numbers can be recomputed from the answers files with `python -m smt.score`.

## Architecture

What was built and run (boxes marked "not done" are in design.md only):

```
 invoice-audit-agent generator (vendored, pinned by hash)
   |
   v
 smt.build_data --> train / dev / test JSONL + leakage report      (Kaggle data kernel, needs Tesseract)
   |
   v
 Kaggle T4: SFT (TRL + PEFT LoRA) --> adapter --> smt.generate --> answers_*.jsonl
   |                          \--> DPO rounds (pairs from own samples)  (no gain, see below)
   v
 smt.score (vendored scorer, paired bootstrap) --> results/*/score_*.json --> README tables
   ^
   |  baselines: rules reader | base 0.8B few-shot | Claude Sonnet (anthropic job)
   |  not done: prompted 2B, merged/GGUF release
 smt.demo: rules reader by default, base model or adapter by flag
```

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
make demo                         # reads a generated invoice PDF with the rules reader (no model, no download)
make test-all                     # adds the three slow tests that build the full test split (about 5 minutes; they pass with and without Tesseract)
python -m smt.score --records <test_records.jsonl> --answers results/sft-r16-n2000-s1_2026-12-15/answers_test.jsonl \
    --name sft --out /tmp/score_test.json
```

Demo (`src/smt/demo.py`, real output in `docs/demo-output.txt`):

```
python -m smt.demo --sample                   # make a sample invoice PDF, read it with the rules reader, print JSON
python -m smt.demo invoice.pdf                # any text or scanned invoice PDF (scans need Tesseract)
python -m smt.demo invoice.pdf --model Qwen/Qwen3.5-0.8B --adapter path/to/adapter [--schema-prompt]
```

Without `--model` the reader is the rules baseline, which gets no test invoice fully right (see the table), so the default demo shows the interface, not the
fine-tuned model. The adapter is not in the repo; train one with `kaggle/run` (or use any LoRA folder) and pass it with `--adapter`. The output says whether the
agent's parser accepts the answer; the exit code is 1 when it does not.

The records file is produced by the data kernel (`kaggle/data-build`), which needs Tesseract and the vendored generator.
Training needs `pip install -e '.[train]'` and a GPU; the settings that produced the table are in
`results/sft-r16-n2000-s1_2026-12-15/config.yaml` and `versions.json`.

### Seeds

Seeds (`results/sft-r16-n2000-s1_2026-12-15/`, `results/sft-r16-n2000-s2_2026-12-16/`, `results/sft-r16-n2000-s3_2026-12-16/`; r16, 2,000 invoices,
same records, only the training seed changes; dev 300, test 150). Mean over 3 seeds, with the lowest and highest seed in brackets:

| Split | Valid output | Fully correct | Line F1 | Mean field accuracy |
|---|---|---|---|---|
| dev (layout `banner`) | 99.9% (99.7 to 100) | 77.7% (74.0 to 79.7) | 0.903 (0.893 to 0.912) | 0.990 (0.989 to 0.993) |
| test (2 unseen layouts) | 61.3% (46.7 to 76.7) | 3.3% (0 to 5.3) | 0.651 (0.589 to 0.770) | 0.525 (0.428 to 0.666) |

Per seed, fully correct on dev: 239, 222, 238 of 300; on test: 8, 7, 0 of 150. Three seeds are enough to see the spread, not to put an
interval on the mean. Dev is stable across seeds; on unseen layouts the seeds differ by up to 30 points in valid output, so the earlier
single-seed rank and data-size differences on test (a few points) are inside this spread and should not be read as effects. (Part of the spread may be the
same-seed difference described below, not seed variance.)

## The same configuration gave very different test results

Run 12-15 (the first seed-1 run, in the tables above), the SFT half of the round-1 DPO job (12-17) and the SFT half of round 3 (12-19) have the same SFT
config, the same package versions, the same data hash and loss curves equal to four decimals (step 250: 0.00294, 0.00298, 0.00299). On test they differ:

| Run (all seed 1) | Valid output | Fully correct | Mean field accuracy |
|---|---|---|---|
| 12-15 | 46.7% | 8/150 | 0.428 |
| 12-17 SFT half of round 1 | 100% | 20/150 | 0.893 |
| 12-19 SFT half of round 3 | 99.3% | 20/150 | 0.888 |
| 12-19 check run (below) | 87.3% | 21/150 | 0.784 |

Only 4 of 150 test answers of the 12-15 run equal the round-3 answers, while round 1 and round 3 share 104 of 150. In the 12-15 run 61 of 75 `letterhead`
answers contain `"kind":"Integrated Tax"`; in round 3 none do. This is the same seed, so the earlier text calling it "seed noise" was wrong: it is run-to-run
non-determinism or an environment difference. Cause not found. The result folders of those days do not record the GPU (Kaggle can assign a P100 or a T4; the
kernel log noted a T4 for the runs in `docs/progress.md`), and nothing was regenerated twice from one adapter. From now on every kernel run writes
`hardware.json` (GPU name, driver, memory) next to `versions.json`, and `train_speed.json` is fixed (it was `[]` in all older folders; use `steps.json` for
older training times).

What follows for the conclusions: the three-seed table above (12-15, 12-16 for s2 and s3) may be measuring this unexplained difference as well as seed
variance, so its test spread is not a clean seed effect. Paired bootstrap against few-shot on the same 150 test invoices
(`results/paired_vs_fewshot_test_2026-12-19/`, SFT minus few-shot, 95% interval):

| SFT run | Mean field accuracy difference | Fully correct difference |
|---|---|---|
| seed 1, 12-15 | -0.434 (-0.515 to -0.353) | -7.3 pts (-14.0 to -0.7) |
| seed 2, 12-16 | -0.196 (-0.264 to -0.129) | -8.0 pts (-14.7 to -1.3) |
| seed 3, 12-16 | -0.381 (-0.453 to -0.310) | -12.7 pts (-18.7 to -7.3) |
| seed 1, 12-17 (round 1 SFT) | +0.031 (+0.013 to +0.049) | +0.7 pts (-6.0 to +7.3) |
| seed 1, 12-19 (round 3 SFT) | +0.025 (+0.009 to +0.041) | +0.7 pts (-6.0 to +7.3) |

So with the two later runs the adapter is slightly better than few-shot on field accuracy and tied on fully correct (20 against 19 of 150); with the three
other runs it is clearly worse. Which of these a fresh training run gives is not predictable from what this repo recorded. The supportable statement is: on
unseen layouts the fine-tuned 0.8B model ranges from clearly worse than to roughly level with a prompted base model, and the range is not explained.
The few-shot comparison also differs in prompt (see above).

## Preference tuning, round 1: did nothing

`results/sft-dpo-r16-n2000-s1_round1_2026-12-17/`. SFT (r16, 2,000 invoices, seed 1) then DPO on 300 training invoices x 4 samples at temperature 0.8.
Only 38 preference pairs came out (231 of 300 invoices were answered correctly in all four samples; on-policy share of the pairs 7.9%).
DPO logged `grad_norm` nan and loss 0.6931 at every one of its 5 steps: under fp16 no update was applied, so SFT+DPO is the SFT adapter and its answers are byte-identical
to it (dev 245/300, test 20/150, valid 100% for both). This is not a result about DPO; it is a bug (fixed: fp32 and a check that stops the run on non-finite gradients).
Side note: retraining SFT with seed 1 gave 20/150 on test here and 8/150 in the earlier seed-1 run; see the previous section (same seed, unexplained).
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
scored far better on test (valid 99.3%) than the three seeds above (46.7 to 76.7%), which is the same-seed difference described above; the SFT vs SFT+DPO
comparison is within one session and one seed, so it is a paired but single comparison.

## Time and cost

`results/cost_latency_2026-12-19.json` (from `scripts/cost_report.py`, reading `steps.json` and `generate_stats_test.json` of each run). One Kaggle T4, fp16,
Hugging Face `generate`, batch 8 (4 for few-shot), 150 test invoices of about 300 generated tokens each. This is batch wall-clock, not a serving benchmark.

| System | Training | Generation per invoice | Generation per 1,000 invoices |
|---|---|---|---|
| SFT, r16, 2,000 invoices, 2 epochs | 4,743 s (79 min) | 2.9 s | 2,859 s (48 min) |
| SFT, r16, 1,000 / 500 invoices | 2,379 s / 1,246 s | 2.9 s | about 2,900 s |
| DPO on top of SFT (65 pairs) | 385 s, plus 3,874 s sampling answers | 3.2 s | 3,205 s |
| Few-shot base (3 examples in the prompt, no training) | none | 4.6 s | 4,552 s |

Generation per invoice is 2.9 s for the adapter (batch 8) and 4.6 s for the few-shot base model (batch 4). The few-shot prompt is longer (3 examples), but the two ran at
different batch sizes, so how much of the gap is the prompt and how much is the batch size was not separated. At an assumed 0.35 USD per T4 hour
(an assumption: the runs used free Kaggle quota) training one SFT run is about 0.46 USD and 1,000 invoices cost about 0.28 USD to read. CPU latency and a
quantized model were not measured.

Large-model row (`results/claude_sonnet-5-5_fewshot3_test_2026-12-19/`: answers, `score_test.json`, `usage.json`, `run.json`): Claude Sonnet 5.5 with the same
system prompt and 3 examples as the few-shot base model gets 131 of 150 test invoices fully correct (87.3%, 82 to 92), mean field accuracy 0.980 (0.959 to 0.994)
and line F1 0.978; 2 answers were not valid output. It is one run at the API default temperature, so repeating it may move the numbers a little. It cost 1.90 USD
for the 150 invoices (617,541 input and 66,396 output tokens at 2 and 10 USD per million, the price page of 2026-12-19), about 12.7 USD per 1,000 invoices, against
an assumed 0.28 USD for the adapter on a rented T4 (an assumption, see above). On the unseen layouts the large prompted model is far ahead of every
fine-tuned adapter and of the prompted 0.8B base model; the fine-tuned models do not beat it, which answers the brief's question for this task: no. The model
id and prices are those of the day; the model may change behind an alias, so this is a dated measurement.

## Check run (2026-12-19)

One more SFT r16 seed 1 training (same config and data hashes, `data_hash_check.json` equal) on Kaggle, hardware recorded as two Tesla T4, then the test split generated three times from that one adapter
(`results/sft-r16-n2000-s1_check_run_2026-12-19/`).

- Generation is deterministic: the plain-prompt answers of the two generations are byte-identical (`cmp` equal, same score). So the same-seed differences come from training
  (or the environment), not from sampling noise at generation time. Which one was not isolated; this is a fourth seed-1 training and it again differs from the others
  (test valid 87.3%, 21/150 fully correct, mean field accuracy 0.784, 0.733 to 0.832).
- Prompt: with the schema system prompt (the one the few-shot base model gets) the same adapter gives 100% valid output, mean field accuracy 0.830 (0.814 to 0.845) but only
  13/150 fully correct, against 21/150 with the plain prompt. It fixes some fields (supplier name, place of supply, round off) and breaks others (cgst_rate 0.11, igst_rate 0.03
  against 0.80 and 0.95). The adapter was trained with the plain prompt, so this is out of distribution for it; one run, no claim beyond that it is not a clear improvement.
- Training took 4,627 s for 250 steps (`train_speed.json`).

## Runs added in the measure stage

The Claude comparison (`scripts/claude_job.sh`, an `anthropic` job) and the Kaggle check run were both done on 2026-12-19; results are in the sections above.

## Not done

- No prompted 2B model, and no 3-seed DPO ablation (each seed is about 4.5 GPU hours): the 0.8B few-shot row answers the prompted-small question and the
  Kaggle quota went to the rank, size, seed and DPO runs.
- Latency was measured on a T4 only, not on a CPU, and no model is quantized.
- DPO: one run of one seed; the SFT-only against SFT+DPO ablation is that single comparison.
- The same-seed difference above has no explanation yet. The check run ruled out nondeterministic generation but not nondeterministic training (see "Check run").

## Needs the owner

- Merged and quantized weights and the model card on the Hugging Face hub (the brief says the owner uploads it). The adapter is not saved by the Kaggle kernel
  into the repo; the check run trained one but `kaggle/run/run.py` does not keep it as an output, so it would need a dataset output.

## Limitations

- Synthetic invoices from one generator with a fixed list of suppliers: supplier names and GSTINs repeat across splits (the unseen-identity
  variant exists to show this).
- One training run per table row; three seeds exist only for r16 with 2,000 invoices. Preference tuning: round 1 was a no-op (bug), round 2 crashed, round 3 is a single run (one seed) and DPO did not help.
- Test layouts differ from training layouts by design; the failures there are the main finding so far.
- No model is released. The one-command demo (`make demo`) runs the rules reader; running the fine-tuned model needs an adapter you train yourself.

MIT licence, Amit Kumar Verma.
