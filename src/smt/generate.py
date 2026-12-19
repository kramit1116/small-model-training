"""Greedy answers from a model (optionally with a LoRA adapter) for a records file, written as answers JSONL.

    python -m smt.generate --records data/v1/dev.jsonl --base Qwen/Qwen3.5-0.8B --revision <hash> \
        --adapter runs/x/adapter --out runs/x/answers_dev.jsonl

Score the result with `python -m smt.score`. Decoding is unconstrained: a malformed answer stays malformed, which is
what the valid-output rate measures. `--tiny` is the CPU test path (random model, see `smt.train_sft`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from smt.train_sft import load_records, tiny_model_and_tokenizer
from smt.vendor import ensure


def fewshot_system(system: str, schema: dict[str, Any]) -> str:
    """The reader's rules plus the target schema in words, which the zero-shot baseline lacked."""
    return (
        f"{system}\n\nAnswer with one JSON object only, no markdown fence, no explanation. It must have exactly these "
        "keys (taxes is a list; each tax has kind, rate and amount; kind is exactly CGST, SGST or IGST, whatever label "
        "the page prints; each line has only the line keys shown):\n"
        f"{json.dumps(schema, separators=(',', ':'))}"
    )


def pick_indices(layouts_in_order: list[str], k: int) -> list[int]:
    """Positions of the `k` examples: one layout after another (sorted by name), first of each. Deterministic."""
    by_layout: dict[str, list[int]] = {}
    for i, name in enumerate(layouts_in_order):
        by_layout.setdefault(name, []).append(i)
    layouts = sorted(by_layout)
    picked: list[int] = []
    depth = 0
    while layouts and len(picked) < k and depth < max(len(v) for v in by_layout.values()):
        for name in layouts:
            if depth < len(by_layout[name]) and len(picked) < k:
                picked.append(by_layout[name][depth])
        depth += 1
    return picked


def pick_examples(train: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """`k` training records, one layout after another (sorted by name), first records of the file. Deterministic."""
    return [train[i] for i in pick_indices([r["layout"] for r in train], k)]


def build_messages(system: str, prompt: str, examples: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}]
    for ex in examples or []:
        msgs += [{"role": "user", "content": ex["prompt"]}, {"role": "assistant", "content": ex["answer"]}]
    return msgs + [{"role": "user", "content": prompt}]


def answer_batch(model: Any, tok: Any, prompts: list[list[dict[str, str]]], max_new: int) -> tuple[list[str], int]:
    """Greedy decode a batch (left padded). Returns the answers and the number of generated tokens."""
    import torch

    tok.padding_side = "left"
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1] :]
    answers = [tok.decode(row, skip_special_tokens=True).strip() for row in new]
    n_tokens = int((new != tok.pad_token_id).sum())
    return answers, n_tokens


def sample_batch(
    model: Any, tok: Any, prompts: list[list[dict[str, str]]], k: int, temperature: float, max_new: int, seed: int
) -> list[list[str]]:
    """`k` sampled answers for each prompt (temperature sampling, left padded, seeded)."""
    import torch

    torch.manual_seed(seed)
    tok.padding_side = "left"
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
            num_return_sequences=k, pad_token_id=tok.pad_token_id,
        )  # fmt: skip
    new = out[:, enc["input_ids"].shape[1] :]
    flat = [tok.decode(row, skip_special_tokens=True).strip() for row in new]
    return [flat[i * k : (i + 1) * k] for i in range(len(prompts))]


def load_model(base: str, revision: str | None, adapters: list[Path], tiny: bool, rows: list[dict[str, Any]]) -> Any:
    """Base model with LoRA adapters applied in order: every adapter but the last is merged into the weights, so a
    second-stage adapter (DPO) sits on top of the first (SFT), which is how it was trained."""
    import torch

    from smt.data import SYSTEM

    if tiny:
        model, tok = tiny_model_and_tokenizer(rows, SYSTEM, 1)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(base, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            base, revision=revision, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    if adapters:
        from peft import PeftModel

        for i, a in enumerate(adapters):
            model = PeftModel.from_pretrained(model, str(a))
            if i < len(adapters) - 1:
                model = model.merge_and_unload()
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")
    return model, tok


def run_samples(
    records: Path, out: Path, base: str, revision: str | None, adapters: list[Path], k: int, temperature: float,
    seed: int = 1, batch: int = 2, max_new: int = 700, tiny: bool = False, limit: int | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Write {"id", "answers": [k sampled answers]} for each record (the input of `smt.pairs`)."""
    ensure()
    from smt.data import SYSTEM

    rows = load_records(records, limit)
    model, tok = load_model(base, revision, adapters, tiny, rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    got: dict[str, list[str]] = {}
    t0 = time.time()
    for s in range(0, len(order), batch):
        part = [rows[i] for i in order[s : s + batch]]
        res = sample_batch(
            model, tok, [build_messages(SYSTEM, r["prompt"]) for r in part], k, temperature, max_new, seed + s
        )
        got.update({r["id"]: a for r, a in zip(part, res, strict=True)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"id": r["id"], "answers": got[r["id"]]}) + "\n" for r in rows))
    return {"invoices": len(rows), "samples_each": k, "seconds": round(time.time() - t0, 1)}


def run(
    records: Path, out: Path, base: str, revision: str | None, adapter: Path | None,
    batch: int = 8, max_new: int = 700, tiny: bool = False, limit: int | None = None,
    fewshot: int = 0, train: Path | None = None, pre_adapter: Path | None = None, schema_prompt: bool = False,
) -> dict[str, Any]:  # fmt: skip

    ensure()
    from invoice_audit.extraction.model_reader import SCHEMA

    from smt.data import SYSTEM

    rows = load_records(records, limit)
    system, examples = SYSTEM, None
    if schema_prompt:  # the few-shot system prompt without examples, for adapters (R2: same prompt as the base model)
        system = fewshot_system(SYSTEM, SCHEMA)
    if fewshot:
        if train is None:
            raise SystemExit("--fewshot needs --train")
        system, examples = fewshot_system(SYSTEM, SCHEMA), pick_examples(load_records(train, None), fewshot)
    model, tok = load_model(base, revision, [x for x in (pre_adapter, adapter) if x], tiny, rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))  # similar lengths per batch
    answers: dict[str, str] = {}
    t0, tokens = time.time(), 0
    for s in range(0, len(order), batch):
        part = [rows[i] for i in order[s : s + batch]]
        prompts = [build_messages(system, r["prompt"], examples) for r in part]
        got, n = answer_batch(model, tok, prompts, max_new)
        tokens += n
        answers.update({r["id"]: a for r, a in zip(part, got, strict=True)})
    secs = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"id": r["id"], "answer": answers[r["id"]]}) + "\n" for r in rows))
    return {"invoices": len(rows), "seconds": round(secs, 1), "generated_tokens": tokens, "batch": batch}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=700)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fewshot", type=int, default=0, help="number of training examples shown in the prompt")
    ap.add_argument("--train", type=Path, default=None, help="train.jsonl the examples come from")
    ap.add_argument("--schema-prompt", action="store_true", help="system prompt with the schema in words, no examples")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--pre-adapter", type=Path, default=None, help="adapter merged first (SFT, under a DPO one)")
    ap.add_argument("--samples", type=int, default=0, help="sample this many answers per record instead of greedy")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.samples:
        adapters = [x for x in (a.pre_adapter, a.adapter) if x]
        print(json.dumps(run_samples(
            a.records, a.out, a.base, a.revision, adapters, a.samples, a.temperature, a.seed, a.batch, a.max_new,
            a.tiny, a.limit,
        )))  # fmt: skip
        return
    stats = run(
        a.records,
        a.out,
        a.base,
        a.revision,
        a.adapter,
        a.batch,
        a.max_new,
        a.tiny,
        a.limit,
        a.fewshot,
        a.train,
        a.pre_adapter,
        a.schema_prompt,
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
