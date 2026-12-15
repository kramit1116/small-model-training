"""Kaggle kernel: one full SFT run and its evaluation, driven by `kaggle/run/job.json` of the cloned repo.

    {"config": "configs/<name>.yaml", "splits": ["dev", "test", "test_unseen"], "limit": null}

Rebuilds nothing: the data comes from the output of the smt-data-build kernel and its hashes must equal
results/data_report.json. Trains the config (LoRA SFT on one T4), then for every split generates greedy answers and
scores them with the agent's own scoring path. Small files only go to /kaggle/working/out (answers, scores, loss
curve, speeds); the adapter stays on Kaggle (a job returns at most 3 MB per file).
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
    done = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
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
        logs = json.loads(sorted(rd.glob("checkpoint-*/trainer_state.json"))[-1].read_text())["log_history"]
        (out / "train_speed.json").write_text(json.dumps([h for h in logs if "train_runtime" in h][-1:], indent=2))
    FEWSHOT = int(
        JOB.get("fewshot") or 0
    )  # examples from train.jsonl in the prompt, with the schema; only for the base model
    fewshot_args = ["--fewshot", str(FEWSHOT), "--train", str(data / "train.jsonl")] if FEWSHOT else []
    if JOB.get("batch"):
        fewshot_args += ["--batch", str(JOB["batch"])]
    tag = f"-fewshot{FEWSHOT}" if FEWSHOT else "-zeroshot"
    for split in JOB["splits"]:
        rows = [json.loads(x) for x in (data / f"{split}.jsonl").read_text().splitlines()]
        cap = (JOB.get("limits") or {}).get(split) or JOB.get("limit")
        if cap:
            rows = rows[: int(cap)]
        records = WORK / f"{split}_records.jsonl"
        records.write_text("".join(json.dumps(r) + "\n" for r in rows))
        answers = out / f"answers_{split}.jsonl"
        adapter_args = [] if BASELINE else ["--adapter", str(rd / "adapter")]
        stats = sh(
            f"generate-{split}", py, "-m", "smt.generate", "--records", str(records), "--base", cfg["base_model"],
            "--revision", cfg["base_revision"], *adapter_args, "--out", str(answers), *fewshot_args,
            cwd=repo, check=False,
        )  # fmt: skip
        (out / f"generate_stats_{split}.json").write_text(stats)
        sh(f"score-{split}", py, "-m", "smt.score", "--records", str(records), "--answers", str(answers),
           "--name", f"{cfg['name']}{tag if BASELINE else ''}-{split}", "--out", str(out / f"score_{split}.json"),
           cwd=repo, check=False)  # fmt: skip


for config_file in CONFIGS:
    try:
        run_one(config_file)
    except SystemExit as e:  # one failed run must not lose the others; steps.json says which one failed
        steps[f"{config_file}:aborted"] = {"exit": 1, "reason": str(e)}
        (OUT / "steps.json").write_text(json.dumps(steps, indent=2))
        if len(CONFIGS) == 1:
            raise
print("done")
