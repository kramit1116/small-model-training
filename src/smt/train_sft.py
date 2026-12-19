"""LoRA supervised fine-tuning on the invoice records (TRL SFTTrainer + PEFT), loss on the answer tokens only.

`python -m smt.train_sft --config configs/x.yaml --data data/v1` trains on the first `train_size` records of
`train.jsonl` (the files are nested prefixes). A run directory with the same config and data resumes from its newest
checkpoint. `--tiny` builds a random few-parameter Qwen2 model and a tokenizer trained on the data itself, so the whole
path can be tested on CPU without downloading anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from smt.config import RunCfg, load_config
from smt.rundir import prepare
from smt.vendor import ensure

TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def load_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def to_example(rec: dict[str, Any], system: str) -> dict[str, Any]:
    """Prompt and completion kept apart, so the trainer can leave the prompt out of the loss."""
    return {
        "prompt": [{"role": "system", "content": system}, {"role": "user", "content": rec["prompt"]}],
        "completion": [{"role": "assistant", "content": rec["answer"]}],
    }


def data_hash(train: Path) -> str:
    return hashlib.sha256(train.read_bytes()).hexdigest()


def length_report(rows: list[dict[str, Any]], tokenizer: Any, system: str, max_len: int) -> dict[str, Any]:
    """Token lengths of prompt + answer, and the share that would be cut at `max_len` (the design target is zero)."""
    lens = []
    for r in rows:
        ex = to_example(r, system)
        text = tokenizer.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)
        lens.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    lens.sort()
    n = len(lens)
    return {
        "n": n,
        "max_seq_len": max_len,
        "min": lens[0],
        "median": lens[n // 2],
        "p95": lens[int(n * 0.95)],
        "max": lens[-1],
        "share_cut": round(sum(1 for x in lens if x > max_len) / n, 4),
    }


def tiny_model_and_tokenizer(rows: list[dict[str, Any]], system: str, seed: int) -> tuple[Any, Any]:
    """A random model with about 100k parameters and a BPE tokenizer trained on the records, for CPU tests."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    specials = ["<unk>", "<pad>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"]
    tok.train_from_iterator(
        [system] + [r["prompt"] + r["answer"] for r in rows],
        trainers.BpeTrainer(
            vocab_size=600, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<|end|>")  # type: ignore[no-untyped-call]
    fast.chat_template = TEMPLATE
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=4096, pad_token_id=fast.pad_token_id,
        eos_token_id=fast.eos_token_id, tie_word_embeddings=True,
    )  # fmt: skip
    return Qwen2ForCausalLM(cfg), fast


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def final_speed(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The trainer's closing log entry, which holds train_runtime and samples per second (empty if there is none)."""
    return [h for h in log_history if "train_runtime" in h][-1:]


def train(cfg: RunCfg, data_dir: Path, tiny: bool = False, max_steps: int | None = None) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer  # type: ignore[attr-defined]

    ensure()
    from smt.data import SYSTEM

    train_path = data_dir / "train.jsonl"
    rows = load_records(train_path, cfg.data.train_size)
    rows = [r for r in rows if r["layout"] in cfg.data.train_layouts]
    if not rows:
        raise SystemExit("no training records for these layouts")
    run_dir, resume = prepare(cfg, git_commit(), data_hash(train_path))
    if tiny:
        model, tokenizer = tiny_model_and_tokenizer(rows, SYSTEM, cfg.sft.seed)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, revision=cfg.base_revision, torch_dtype=torch.float32
        )
    report = length_report(rows, tokenizer, SYSTEM, cfg.sft.max_seq_len)
    (run_dir / "length_report.json").write_text(json.dumps(report, indent=2))
    if report["share_cut"] > 0:
        print(f"WARNING: {report['share_cut']:.2%} of examples are longer than max_seq_len", flush=True)
    ds = Dataset.from_list([to_example(r, SYSTEM) for r in rows])
    cpu = not torch.cuda.is_available()
    args = SFTConfig(
        output_dir=str(run_dir),
        per_device_train_batch_size=cfg.sft.per_device_batch,
        gradient_accumulation_steps=cfg.sft.grad_accum,
        learning_rate=cfg.sft.learning_rate,
        num_train_epochs=cfg.sft.epochs,
        max_steps=max_steps if max_steps else -1,
        warmup_steps=cfg.sft.warmup_ratio,  # a float below 1 is a share of all steps
        lr_scheduler_type="cosine",
        save_strategy="steps",
        save_steps=cfg.sft.save_every_steps,
        logging_steps=5,
        seed=cfg.sft.seed,
        data_seed=cfg.sft.seed,
        fp16=cfg.sft.fp16 and not cpu,
        use_cpu=cpu,
        gradient_checkpointing=not tiny,
        max_length=cfg.sft.max_seq_len,
        completion_only_loss=True,
        report_to="none",
    )
    lora = LoraConfig(
        r=cfg.lora.rank, lora_alpha=cfg.lora.effective_alpha, lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules), task_type="CAUSAL_LM",
    )  # fmt: skip
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tokenizer, peft_config=lora)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(run_dir / "adapter"))
    history = [h for h in trainer.state.log_history if "loss" in h]
    (run_dir / "loss_curve.json").write_text(json.dumps([{"step": h["step"], "loss": h["loss"]} for h in history]))
    (run_dir / "train_speed.json").write_text(json.dumps(final_speed(trainer.state.log_history), indent=2))
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tiny", action="store_true", help="random tiny model and tokenizer from the data (CPU test)")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()
    print(train(load_config(a.config), a.data, a.tiny, a.max_steps))


if __name__ == "__main__":
    main()
