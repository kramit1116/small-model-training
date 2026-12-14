# Models

Checked 2026-12-14 from search results of the official Hugging Face pages ([Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B),
[Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)); the session cannot open huggingface.co, so no commit hash could be read.

| Role | Model | Licence | Notes |
|---|---|---|---|
| Fine-tuned model and its prompted baselines | `Qwen/Qwen3.5-0.8B` | Apache-2.0 (model card metadata) | About 0.8 B parameters. Same family as the agent's local reader (Qwen3.5-2B), so size, not family, is what differs. |
| Fallback | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 | Used only if Qwen3.5-0.8B does not train on a T4 with the pinned library versions; the change would be recorded in design.md section 10. |

Revision: not known yet. The first Kaggle kernel that loads the model must write the resolved commit hash into its output
(`model_revision` in the run manifest), and every later run pins that hash. Until then no result may claim a revision.
