"""Kaggle kernel: SFT probe on a T4. Rebuilds the data (hashes must equal results/data_report.json), loads the base
model and records its revision, trains a few steps to measure tokens per second, then generates for a slice of dev
and scores it. Everything written to /kaggle/working/out is kept (small files only).

Environment overrides: SMT_INPUT, SMT_WORK, SMT_TRAIN_N (data), SMT_STEPS (probe steps), SMT_DEV_LIMIT.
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

# Two T4s are visible; TRL's SFTTrainer refuses nn.DataParallel, so train on one (see docs/progress.md).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
INPUT = Path(os.environ.get("SMT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("SMT_WORK", "/kaggle/working"))
STEPS = int(os.environ.get("SMT_STEPS", "40"))
DEV_LIMIT = os.environ.get("SMT_DEV_LIMIT", "100")
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)
steps: dict[str, dict] = {}


def sh(name: str, *cmd: str, cwd: Path | None = None, check: bool = True) -> str:
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    done = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    print(done.stdout[-3000:], done.stderr[-3000:], flush=True)
    steps[name] = {"exit": done.returncode, "seconds": round(time.time() - t0, 1)}
    (OUT / "steps.json").write_text(json.dumps(steps, indent=2))
    if check and done.returncode:
        raise SystemExit(f"failed: {name}")
    return done.stdout


bundle = next(iter(glob.glob(str(INPUT / "**" / "repo.bundle"), recursive=True)))
repo = WORK / "repo"
shutil.rmtree(repo, ignore_errors=True)
sh("clone", "git", "clone", "-q", bundle, str(repo))
py = sys.executable
sh("install", py, "-m", "pip", "install", "-q", "-e", ".[data,train]", cwd=repo)
# Kaggle ships torchao 0.10, which PEFT 0.21 refuses to import past ("only versions above 0.16.0"); LoRA does not need it.
sh("drop-torchao", py, "-m", "pip", "uninstall", "-y", "torchao")
versions = sh("versions", py, "-m", "pip", "list", "--format=json", cwd=repo)
wanted = ("torch", "transformers", "peft", "trl", "datasets", "accelerate")
(OUT / "versions.json").write_text(
    json.dumps({p["name"]: p["version"] for p in json.loads(versions) if p["name"].lower() in wanted}, indent=2)
)
# the data comes from the output of the smt-data-build kernel (its hashes are checked), so no GPU time goes on OCR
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

cfg = yaml.safe_load((repo / "configs" / "kaggle-probe.yaml").read_text())
from huggingface_hub import model_info  # noqa: E402

cfg["base_revision"] = model_info(cfg["base_model"]).sha  # the first run pins the revision every later run uses
cfg["output_dir"] = str(WORK / "runs")
(OUT / "model_revision.json").write_text(
    json.dumps({"base_model": cfg["base_model"], "revision": cfg["base_revision"]})
)
cfg_path = WORK / "cfg.yaml"
cfg_path.write_text(yaml.safe_dump(cfg))
sh(
    "probe",
    py,
    "-m",
    "smt.train_sft",
    "--config",
    str(cfg_path),
    "--data",
    str(data),
    "--max-steps",
    str(STEPS),
    cwd=repo,
)
rd = WORK / "runs" / cfg["name"]
for f in ("length_report.json", "loss_curve.json", "manifest.json", "config.yaml"):
    shutil.copy(rd / f, OUT / f)
logs = json.loads(sorted(rd.glob("checkpoint-*/trainer_state.json"))[-1].read_text())["log_history"]
(OUT / "probe_speed.json").write_text(json.dumps([h for h in logs if "train_runtime" in h][-1:], indent=2))
# score a slice of dev: the records file is cut to the same slice so missing answers are not counted as failures
dev = [json.loads(x) for x in (data / "dev.jsonl").read_text().splitlines()][: int(DEV_LIMIT)]
(WORK / "dev_slice.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
gen = sh("generate", py, "-m", "smt.generate", "--records", str(WORK / "dev_slice.jsonl"), "--base", cfg["base_model"],
         "--revision", cfg["base_revision"], "--adapter", str(rd / "adapter"),
         "--out", str(OUT / "answers_dev_probe.jsonl"), cwd=repo, check=False)  # fmt: skip
(OUT / "generate_stats.json").write_text(gen)
answers = str(OUT / "answers_dev_probe.jsonl")
sh("score", py, "-m", "smt.score", "--records", str(WORK / "dev_slice.jsonl"), "--answers", answers,
   "--name", "sft-probe-dev", "--out", str(OUT / "dev_probe_score.json"), cwd=repo, check=False)  # fmt: skip
print("done")
