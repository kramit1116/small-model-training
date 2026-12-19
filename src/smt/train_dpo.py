"""Preference tuning (DPO) on top of a trained SFT adapter, from pairs made by `smt.pairs`.

`python -m smt.train_dpo --config configs/x.yaml --data data/v1 --sft-adapter runs/x/adapter --pairs runs/x/pairs.jsonl`

The SFT adapter is merged into the base weights and a fresh LoRA adapter is trained on top. The reference model for the
DPO loss is then "adapter off", which is exactly the SFT model; with the SFT adapter still attached the reference would
be the plain base model and the loss would pull the model back towards it. The output is the DPO adapter alone: at
inference it is stacked on the SFT adapter (`smt.generate --pre-adapter`). A directory with checkpoints resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from smt.config import RunCfg, load_config
from smt.rundir import ConfigChanged, latest_checkpoint
from smt.train_sft import load_records, tiny_model_and_tokenizer
from smt.vendor import ensure


def to_pair_example(pair: dict[str, Any], system: str) -> dict[str, Any]:
    """Conversational DPO row: the prompt is shared, chosen and rejected are one assistant turn each."""
    return {
        "prompt": [{"role": "system", "content": system}, {"role": "user", "content": pair["prompt"]}],
        "chosen": [{"role": "assistant", "content": pair["chosen"]}],
        "rejected": [{"role": "assistant", "content": pair["rejected"]}],
    }


def assert_finite(history: list[dict[str, Any]]) -> None:
    """Stop a run whose gradients were not finite: under fp16 the first real run logged grad_norm nan at every step,
    the optimiser skipped every update, the loss stayed at ln 2 and the "DPO" model was the SFT model."""
    bad = [h["step"] for h in history if "grad_norm" in h and not math.isfinite(float(h["grad_norm"]))]
    if bad:
        raise SystemExit(
            f"DPO gradients were not finite at steps {bad}: nothing was learned, do not evaluate this adapter"
        )


def dpo_digest(cfg: RunCfg, pairs_path: Path) -> str:
    """Digest of what defines a DPO run: its config section and the exact pairs file."""
    assert cfg.dpo is not None
    body = json.dumps(cfg.dpo.model_dump(mode="json"), sort_keys=True).encode()
    return hashlib.sha256(body + hashlib.sha256(pairs_path.read_bytes()).digest()).hexdigest()[:16]


def guard_dpo_dir(out: Path, digest: str) -> None:
    """Refuse to resume into a DPO directory made with other settings or other pairs (SFT has the same rule)."""
    marker = out / "dpo_digest.txt"
    if marker.exists() and marker.read_text().strip() != digest:
        raise ConfigChanged(f"{out} was made with DPO digest {marker.read_text().strip()}, this run is {digest}")
    out.mkdir(parents=True, exist_ok=True)
    marker.write_text(digest + "\n")


def build_dpo_args(cfg: RunCfg, out: Path, cpu: bool, tiny: bool, max_steps: int | None) -> Any:
    from trl import DPOConfig  # type: ignore[attr-defined]

    d = cfg.dpo
    assert d is not None
    return DPOConfig(
        output_dir=str(out),
        beta=d.beta,
        learning_rate=d.learning_rate,
        num_train_epochs=d.epochs,
        max_steps=max_steps if max_steps else -1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=0.1,
        lr_scheduler_type="cosine",
        save_strategy="steps",
        save_steps=50,
        logging_steps=1,
        seed=d.seed,
        data_seed=d.seed,
        fp16=False,  # fp16 gave nan gradients on the first real run (see assert_finite); the 0.8B model fits in fp32
        bf16=False,  # TRL 1.20 turns bf16 on when fp16 is off; the T4 has no bf16 GEMM, round 2 crashed in backward
        use_cpu=cpu,
        gradient_checkpointing=not tiny,
        max_length=cfg.sft.max_seq_len,
        report_to="none",
    )


def train_dpo(
    cfg: RunCfg, data_dir: Path, sft_adapter: Path, pairs_path: Path, tiny: bool = False, max_steps: int | None = None
) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from trl import DPOTrainer  # type: ignore[attr-defined]

    ensure()
    from smt.data import SYSTEM

    if cfg.dpo is None:
        raise SystemExit("the config has no dpo section")
    d = cfg.dpo
    pairs = load_records(pairs_path, d.max_pairs)
    if not pairs:
        raise SystemExit("no preference pairs")
    out = cfg.run_dir / "dpo"
    guard_dpo_dir(out, dpo_digest(cfg, pairs_path))
    if tiny:
        rows = [
            r
            for r in load_records(data_dir / "train.jsonl", cfg.data.train_size)
            if r["layout"] in cfg.data.train_layouts
        ]
        model, tokenizer = tiny_model_and_tokenizer(rows, SYSTEM, cfg.sft.seed)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, revision=cfg.base_revision, torch_dtype=torch.float32
        )
    model = PeftModel.from_pretrained(model, str(sft_adapter)).merge_and_unload()
    cpu = not torch.cuda.is_available()
    args = build_dpo_args(cfg, out, cpu, tiny, max_steps)
    lora = LoraConfig(
        r=cfg.lora.rank, lora_alpha=cfg.lora.effective_alpha, lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules), task_type="CAUSAL_LM",
    )  # fmt: skip
    ds = Dataset.from_list([to_pair_example(p, SYSTEM) for p in pairs])
    trainer = DPOTrainer(model=model, args=args, train_dataset=ds, processing_class=tokenizer, peft_config=lora)
    resume = latest_checkpoint(out)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    hist = [h for h in trainer.state.log_history if "loss" in h]
    assert_finite(hist)  # before saving: a non-finite run must not leave an adapter that looks usable
    trainer.save_model(str(out / "adapter"))
    keep = ("step", "loss", "grad_norm", "rewards/accuracies", "rewards/margins")
    (out / "loss_curve.json").write_text(json.dumps([{k: h[k] for k in keep if k in h} for h in hist]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--sft-adapter", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()
    print(train_dpo(load_config(a.config), a.data, a.sft_adapter, a.pairs, a.tiny, a.max_steps))


if __name__ == "__main__":
    main()
