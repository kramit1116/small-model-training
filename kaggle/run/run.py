"""Kaggle kernel: one full SFT run and its evaluation, driven by `kaggle/run/job.json` of the cloned repo.

    {"config": "configs/<name>.yaml", "splits": ["dev", "test", "test_unseen"], "limit": null}

Rebuilds nothing: the data comes from the output of the smt-data-build kernel and its hashes must equal
results/data_report.json. Trains the config (LoRA SFT on one T4), then for every split generates greedy answers and
scores them with the agent's own scoring path. Small files only go to /kaggle/working/out (answers, scores, loss
curve, speeds); the adapter stays in /kaggle/working/runs (a job returns at most 3 MB per file).
Environment overrides for tests: SMT_INPUT, SMT_WORK, SMT_JOB.
"""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # TRL's SFTTrainer refuses nn.DataParallel
INPUT = Path(os.environ.get("SMT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("SMT_WORK", "/kaggle/working"))
JOB: dict = {}  # read from the cloned repo (kaggle/run/job.json): Kaggle uploads only run.py, not the file next to it
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)
steps: dict[str, dict] = {}
PREFIX = ""  # set per run when a job has several configs, so steps.json keeps their steps apart


def sh(name: str, *cmd: str, cwd: Path | None = None, check: bool = True) -> str:
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        done = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    except FileNotFoundError as e:  # e.g. nvidia-smi on a CPU machine
        done = subprocess.CompletedProcess(cmd, 127, "", str(e))
    print(done.stdout[-3000:], done.stderr[-3000:], flush=True)
    steps[PREFIX + name] = {"exit": done.returncode, "seconds": round(time.time() - t0, 1)}
    (OUT / "steps.json").write_text(json.dumps(steps, indent=2))
    if check and done.returncode:
        raise SystemExit(f"failed: {name}")
    return done.stdout


bundle = next(iter(glob.glob(str(INPUT / "**" / "repo.bundle"), recursive=True)))
repo = WORK / "repo"
shutil.rmtree(repo, ignore_errors=True)
sh("clone", "git", "clone", "-q", bundle, str(repo))
py = sys.executable
_job = os.environ.get("SMT_JOB") or str(repo / "kaggle" / "run" / "job.json")
JOB.update(json.loads(Path(_job).read_text()))
sh("install", py, "-m", "pip", "install", "-q", "-e", ".[data,train]", cwd=repo)
sh(
    "drop-torchao", py, "-m", "pip", "uninstall", "-y", "torchao"
)  # PEFT refuses Kaggle's old torchao; LoRA does not need it
versions = sh("versions", py, "-m", "pip", "list", "--format=json", cwd=repo)
wanted = ("torch", "transformers", "peft", "trl", "datasets", "accelerate")
(OUT / "versions.json").write_text(
    json.dumps({p["name"]: p["version"] for p in json.loads(versions) if p["name"].lower() in wanted}, indent=2)
)
hardware = sh(  # GPU name, driver, CUDA (R1: a result without its hardware cannot be compared); empty without a GPU
    "hardware", "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader", check=False
)
(OUT / "hardware.json").write_text(json.dumps({"gpu": hardware.strip().splitlines()}, indent=2))
src = next(iter(glob.glob(str(INPUT / "**" / "train.jsonl"), recursive=True))).rsplit("/", 1)[0]
data = Path(src)
expected = json.loads((repo / "results" / "data_report.json").read_text())["file_sha256"]
got = {
    n: hashlib.sha256((data / f"{n}.jsonl").read_bytes()).hexdigest() for n in ("train", "dev", "test", "test_unseen")
}
equal = all(expected[n] == got[n] for n in got)
(OUT / "data_hash_check.json").write_text(
    json.dumps({"expected": {n: expected[n] for n in got}, "got": got, "equal": equal})
)
if not equal:
    raise SystemExit("the data differs from results/data_report.json")

import yaml  # noqa: E402

# job.json: "config" for one run, or "configs" for several in one kernel session (an ablation sweep). With several, each
# run writes to out/<config name>/, and a failed run is recorded in steps.json while the next one still goes ahead.
CONFIGS = JOB.get("configs") or [JOB["config"]]


def run_one(config_file: str) -> None:
    cfg = yaml.safe_load((repo / config_file).read_text())
    cfg["output_dir"] = str(WORK / "runs")
    cfg_path = WORK / "cfg.yaml"
    global PREFIX
    PREFIX = f"{cfg['name']}:" if len(CONFIGS) > 1 else ""
    out = OUT / cfg["name"] if len(CONFIGS) > 1 else OUT
    out.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg))
    BASELINE = bool(JOB.get("baseline"))  # zero-shot: the base model with the same prompt, no training, no adapter
    rd = WORK / "runs" / cfg["name"]
    if not BASELINE:
        sh("train", py, "-m", "smt.train_sft", "--config", str(cfg_path), "--data", str(data), cwd=repo)
        for f in ("length_report.json", "loss_curve.json", "manifest.json", "config.yaml"):
            shutil.copy(rd / f, out / f)
        (out / "train_speed.json").write_text((rd / "train_speed.json").read_text())
    DPO = cfg.get("kind") == "sft+dpo"
    if DPO:
        # Preference tuning: sample answers from the SFT adapter on the first training invoices, build pairs, train DPO
        # on top. The SFT adapter is evaluated in the same run (answers under out/sft/), so SFT and SFT+DPO are compared
        # on the same GPU run rather than against an older, possibly different, SFT training.
        d = cfg["dpo"]
        recs = [json.loads(x) for x in (data / "train.jsonl").read_text().splitlines()]
        keep = [r for r in recs[: cfg["data"].get("train_size", 2000)] if r["layout"] in cfg["data"]["train_layouts"]]
        sub = WORK / "dpo_source.jsonl"
        sub.write_text("".join(json.dumps(r) + "\n" for r in keep[: d["invoices"]]))
        samples, pairs = rd / "samples.jsonl", rd / "pairs.jsonl"
        sh("dpo-sample", py, "-m", "smt.generate", "--records", str(sub), "--base", cfg["base_model"],
           "--revision", cfg["base_revision"], "--adapter", str(rd / "adapter"), "--out", str(samples),
           "--samples", str(d["samples_per_invoice"]), "--temperature", str(d["temperature"]), "--seed", str(d["seed"]),
           "--batch", "2", cwd=repo)  # fmt: skip
        sh("dpo-pairs", py, "-m", "smt.pairs", "--records", str(sub), "--samples", str(samples), "--out", str(pairs),
           "--stats", str(out / "pair_stats.json"), "--max-pairs", str(d["max_pairs"]), "--seed", str(d["seed"]),
           cwd=repo)  # fmt: skip
        sh("dpo-train", py, "-m", "smt.train_dpo", "--config", str(cfg_path), "--data", str(data),
           "--sft-adapter", str(rd / "adapter"), "--pairs", str(pairs), cwd=repo)  # fmt: skip
        shutil.copy(rd / "dpo" / "loss_curve.json", out / "dpo_loss_curve.json")
        kept = [json.loads(x) for x in pairs.read_text().splitlines()]  # without the prompt: a job returns 3 MB a file
        (out / "pairs.jsonl").write_text(
            "".join(json.dumps({k: v for k, v in p.items() if k != "prompt"}) + "\n" for p in kept)
        )
    FEWSHOT = int(
        JOB.get("fewshot") or 0
    )  # examples from train.jsonl in the prompt, with the schema; only for the base model
    fewshot_args = ["--fewshot", str(FEWSHOT), "--train", str(data / "train.jsonl")] if FEWSHOT else []
    if JOB.get("batch"):
        fewshot_args += ["--batch", str(JOB["batch"])]
    tag = f"-fewshot{FEWSHOT}" if FEWSHOT else "-zeroshot"
    # (label, adapter stack, output folder): plain runs have one entry; a DPO run evaluates SFT and SFT+DPO.
    if BASELINE:
        variants = [("", [], out)]
    elif DPO:
        sft, dpo = rd / "adapter", rd / "dpo" / "adapter"
        variants = [("-sft", ["--adapter", str(sft)], out / "sft"),
                    ("-dpo", ["--pre-adapter", str(sft), "--adapter", str(dpo)], out / "dpo")]  # fmt: skip
    else:
        variants = [("", ["--adapter", str(rd / "adapter")], out)]
        # Check runs (job "checks"): the same adapter again with the same prompt (is generation deterministic? R1) and with the
        # schema system prompt of the few-shot baseline (does the prompt explain the SFT failure? R2).
        if "again" in (JOB.get("checks") or []):
            variants.append(("-again", ["--adapter", str(rd / "adapter")], out / "again"))
        if "schema-prompt" in (JOB.get("checks") or []):
            variants.append(("-schemaprompt", ["--adapter", str(rd / "adapter"), "--schema-prompt"], out / "schema_prompt"))
    for split in JOB["splits"]:
        rows = [json.loads(x) for x in (data / f"{split}.jsonl").read_text().splitlines()]
        cap = (JOB.get("limits") or {}).get(split) or JOB.get("limit")
        if cap:
            rows = rows[: int(cap)]
        records = WORK / f"{split}_records.jsonl"
        records.write_text("".join(json.dumps(r) + "\n" for r in rows))
        for label, adapter_args, vout in variants:
            vout.mkdir(parents=True, exist_ok=True)
            answers = vout / f"answers_{split}.jsonl"
            stats = sh(
                f"generate{label}-{split}", py, "-m", "smt.generate", "--records", str(records), "--base",
                cfg["base_model"], "--revision", cfg["base_revision"], *adapter_args, "--out", str(answers),
                *fewshot_args, cwd=repo, check=False,
            )  # fmt: skip
            (vout / f"generate_stats_{split}.json").write_text(stats)
            sh(f"score{label}-{split}", py, "-m", "smt.score", "--records", str(records), "--answers", str(answers),
               "--name", f"{cfg['name']}{label}{tag if BASELINE else ''}-{split}", "--out",
               str(vout / f"score_{split}.json"), cwd=repo, check=False)  # fmt: skip


for config_file in CONFIGS:
    try:
        run_one(config_file)
    except SystemExit as e:  # one failed run must not lose the others; steps.json says which one failed
        steps[f"{config_file}:aborted"] = {"exit": 1, "reason": str(e)}
        (OUT / "steps.json").write_text(json.dumps(steps, indent=2))
        if len(CONFIGS) == 1:
            raise
print("done")
