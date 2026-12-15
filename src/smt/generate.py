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


def pick_examples(train: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """`k` training records, one layout after another (sorted by name), first records of the file. Deterministic."""
    by_layout: dict[str, list[dict[str, Any]]] = {}
    for r in train:
        by_layout.setdefault(r["layout"], []).append(r)
    layouts = sorted(by_layout)
    picked: list[dict[str, Any]] = []
    depth = 0
    while layouts and len(picked) < k and depth < max(len(v) for v in by_layout.values()):
        for name in layouts:
            if depth < len(by_layout[name]) and len(picked) < k:
                picked.append(by_layout[name][depth])
        depth += 1
    return picked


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


def run(
    records: Path, out: Path, base: str, revision: str | None, adapter: Path | None,
    batch: int = 8, max_new: int = 700, tiny: bool = False, limit: int | None = None,
    fewshot: int = 0, train: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    import torch

    ensure()
    from invoice_audit.extraction.model_reader import SCHEMA

    from smt.data import SYSTEM

    rows = load_records(records, limit)
    system, examples = SYSTEM, None
    if fewshot:
        if train is None:
            raise SystemExit("--fewshot needs --train")
        system, examples = fewshot_system(SYSTEM, SCHEMA), pick_examples(load_records(train, None), fewshot)
    if tiny:
        model, tok = tiny_model_and_tokenizer(rows, SYSTEM, 1)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(base, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            base, revision=revision, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")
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
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    stats = run(
        a.records, a.out, a.base, a.revision, a.adapter, a.batch, a.max_new, a.tiny, a.limit, a.fewshot, a.train
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
