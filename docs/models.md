# Models

Checked 2026-12-14 from search results of the official Hugging Face pages ([Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B),
[Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)); the session cannot open huggingface.co, so no commit hash could be read.

| Role | Model | Licence | Notes |
|---|---|---|---|
| Fine-tuned model and its prompted baselines | `Qwen/Qwen3.5-0.8B` | Apache-2.0 (model card metadata) | About 0.8 B parameters. Same family as the agent's local reader (Qwen3.5-2B), so size, not family, is what differs. |
| Fallback | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 | Used only if Qwen3.5-0.8B does not train on a T4 with the pinned library versions; the change would be recorded in design.md section 10. |

Revision: **2fc06364715b967f1860aea9cf38778875588b17** (`Qwen/Qwen3.5-0.8B`, read by the probe kernel on 2026-12-15,
`results/probe_2026-12-15/model_revision.json`). Every config pins it. The model loads and trains with the library versions the probe recorded
(`versions.json`): torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, trl 1.20.0, datasets 4.8.5, accelerate 1.15.0. Two things had to be handled in the
Kaggle kernel: Kaggle's torchao 0.10 breaks PEFT's import (uninstalled), and TRL refuses `nn.DataParallel` when two GPUs are visible (one GPU is used).
