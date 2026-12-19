"""Score a large prompted model (Claude) on the test records, with the same prompt as the few-shot base model.

    python -m smt.claude_eval --records data/test.jsonl --train data/train.jsonl --model <id> --fewshot 3 \
        --usd-per-mtok-in <price> --usd-per-mtok-out <price> --max-usd 1.5 --out results/claude_test

It sends `fewshot_system` (the rules, the schema in words) and the same training examples as `smt.generate --fewshot`
to the Anthropic Messages API, writes `answers_test.jsonl` and `score_test.json` and `usage.json`. The key is read from
`ANTHROPIC_API_KEY` and goes only to api.anthropic.com. Prices are arguments because they change: the run refuses to
start when the pre-run estimate is above `--max-usd`, and stops (and says so in usage.json) when the tokens counted by
the API reach it. Without a key it exits with an error; nothing in this repo calls it by default.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

API = "https://api.anthropic.com/v1/messages"
CHARS_PER_TOKEN = 3.0  # deliberately low: the estimate should be above the real count

Transport = Callable[[dict[str, Any]], dict[str, Any]]


def estimate_usd(
    requests: list[dict[str, Any]], max_out: int, usd_in: float, usd_out: float, out_tokens_each: int | None = None
) -> float:
    """Cost estimate before any call: input from characters, output at `out_tokens_each` (default max_out)."""
    chars = sum(len(r["system"]) + sum(len(m["content"]) for m in r["messages"]) for r in requests)
    out_each = max_out if out_tokens_each is None else out_tokens_each
    return (chars / CHARS_PER_TOKEN * usd_in + len(requests) * out_each * usd_out) / 1e6


def http_transport(key: str) -> Transport:
    def send(body: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(6):
            req = urllib.request.Request(
                API,
                json.dumps(body).encode(),
                {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    out: dict[str, Any] = json.loads(resp.read())
                    return out
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                    time.sleep(2**attempt)
                    continue
                raise SystemExit(f"Anthropic API error {e.code}: {e.read().decode()[:300]}") from None
        raise SystemExit("unreachable")

    return send


def build_request(
    model: str, system: str, prompt: str, examples: list[dict[str, Any]], max_out: int, temperature: float | None
) -> dict[str, Any]:
    from smt.generate import build_messages

    messages = build_messages(system, prompt, examples)[1:]  # the system prompt is a field of its own
    body: dict[str, Any] = {"model": model, "max_tokens": max_out, "system": system, "messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    return body


def run(
    records: Path, train: Path | None, out: Path, model: str, fewshot: int, max_usd: float, usd_in: float,
    usd_out: float, send: Transport, max_out: int = 1200, limit: int | None = None, temperature: float | None = None,
) -> dict[str, Any]:  # fmt: skip
    from invoice_audit.extraction.model_reader import SCHEMA

    from smt import score
    from smt.data import SYSTEM
    from smt.generate import fewshot_system, pick_examples
    from smt.train_sft import load_records

    rows = load_records(records, limit)
    examples = pick_examples(load_records(train, None), fewshot) if fewshot and train else []
    system = fewshot_system(SYSTEM, SCHEMA)
    bodies = [build_request(model, system, r["prompt"], examples, max_out, temperature) for r in rows]
    estimate = estimate_usd(bodies, max_out, usd_in, usd_out, out_tokens_each=max_out // 2)
    if estimate > max_usd:
        raise SystemExit(f"estimated cost {estimate:.2f} USD is above the limit {max_usd:.2f} USD; nothing was sent")
    answers: dict[str, str] = {}
    tok_in = tok_out = 0
    spent, stopped = 0.0, False
    for r, body in zip(rows, bodies, strict=True):
        if spent >= max_usd:
            stopped = True
            break
        resp = send(body)
        answers[r["id"]] = "".join(
            b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"
        ).strip()
        tok_in += int(resp["usage"]["input_tokens"])
        tok_out += int(resp["usage"]["output_tokens"])
        spent = (tok_in * usd_in + tok_out * usd_out) / 1e6
    out.mkdir(parents=True, exist_ok=True)
    answered = [r for r in rows if r["id"] in answers]
    (out / "answers_test.jsonl").write_text(
        "".join(json.dumps({"id": r["id"], "answer": answers[r["id"]]}) + "\n" for r in answered)
    )
    usage = {
        "model": model, "fewshot": fewshot, "invoices_asked": len(rows), "invoices_answered": len(answered),
        "stopped_at_limit": stopped, "input_tokens": tok_in, "output_tokens": tok_out, "usd_in_per_mtok": usd_in,
        "usd_out_per_mtok": usd_out, "spent_usd": round(spent, 4), "estimate_usd": round(estimate, 4),
        "max_usd": max_usd,
    }  # fmt: skip
    (out / "usage.json").write_text(json.dumps(usage, indent=2))
    recs = score.load_records(records)
    keep = {r["id"] for r in answered}
    result = score.run([r for r in recs if r.id in keep], answers, f"{model}-fewshot{fewshot}-test")
    (out / "score_test.json").write_text(json.dumps(result, indent=2))
    return usage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fewshot", type=int, default=3)
    ap.add_argument("--max-usd", type=float, default=float(os.environ.get("CLAUDE_MAX_USD", "1")))
    ap.add_argument("--usd-per-mtok-in", type=float, required=True)
    ap.add_argument("--usd-per-mtok-out", type=float, required=True)
    ap.add_argument("--max-out", type=int, default=1200)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    a = ap.parse_args()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    usage = run(
        a.records, a.train, a.out, a.model, a.fewshot, a.max_usd, a.usd_per_mtok_in, a.usd_per_mtok_out,
        http_transport(key), a.max_out, a.limit, a.temperature,
    )  # fmt: skip
    print(json.dumps(usage))


if __name__ == "__main__":
    main()
