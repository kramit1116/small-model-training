# GPU budget

Measured, not guessed: the probe (`results/probe_2026-12-15/`, Kaggle T4, one GPU, fp16 LoRA rank 16 on all projections, batch 2 with
8 accumulation steps, prompts of 822 to 1,377 tokens, median 998) trained 640 samples in 744.6 s: **0.86 samples per second**, about 860 tokens per
second. Generation (greedy, batch 8, up to 700 new tokens) took 291 s for 100 invoices: **2.9 s per invoice**.

| item | samples | time on one T4 |
|---|---|---|
| train, 2,000 samples, 2 epochs | 4,000 sample-passes | 78 min |
| train, 4,000 samples, 2 epochs | 8,000 | 155 min |
| evaluate dev + test + unseen | 300 + 150 + 130 | 28 min |
| one full run (2,000 samples, 2 epochs, evaluation) | | about 1 h 50 min |

Kaggle gives 30 GPU hours a week and 12 hours per session. A plan that fits one week, with the order of value:

1. main run, 2,000 samples, 2 epochs, seed 1: 1.8 h (this is the first real result).
2. data-size ablation 500 / 1,000 / 2,000 / 4,000 (seed 1): 0.5 + 1.0 + (1.8) + 3.2 h with evaluation on dev only for the smaller ones.
3. rank ablation 8 / 16 / 32 at 2,000 samples: about 3 h.
4. seeds 2 and 3 of the main configuration: 3.6 h.
5. DPO (M5) and release (M7): about 6 h.

Total about 20 h, so the whole programme is inside one week's quota and no single run is near the 12 h limit. If the main run is much worse
than the probe suggests (it should be better: the probe used 500 samples for one epoch and scored 59% fully correct), stop and look at the
failures before spending the rest.

Cost at a stated rate (for the report): Kaggle is free; at a cloud T4 price of about 0.35 USD per hour the whole programme is about 7 USD
(a price assumption to be replaced by the rate quoted on the day the report is written).
