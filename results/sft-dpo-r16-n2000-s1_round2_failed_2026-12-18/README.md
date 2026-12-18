# DPO round 2: crashed in the DPO step (2026-12-18)

Kernel smt-run (control job -27, collected on -28). SFT trained (4,849 s), 8 samples at T 1.0 for 300 invoices drawn (3,834 s) and
62 pairs built (43.6% on-policy, 17.7% invalid-output rejected; `pair_stats.json`). Then `dpo-train` failed in the backward pass:
`gemm input type BFloat16 and output type float is only supported for CUDA devices with compute capability 8.0 or higher`.
Cause: TRL 1.20 `DPOConfig` turns `bf16` on when `fp16` is off, and the T4 is compute capability 7.5. Fixed by `bf16=False`
(`train_dpo.build_dpo_args`, regression test `test_dpo_args_never_use_half_precision`). No SFT-vs-DPO numbers exist from this run.
