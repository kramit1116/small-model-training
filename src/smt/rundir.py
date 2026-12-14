"""A run's output directory: config, manifest, and the rule for resuming.

The directory holds `config.yaml` (what was asked), `manifest.json` (git commit, data hash, config digest) and the
trainer's checkpoints. Starting again in a directory whose config digest differs is refused, so a changed setting
can never silently continue an old run; starting again with the same digest resumes from the newest checkpoint.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from smt.config import RunCfg


class ConfigChanged(RuntimeError):
    pass


def prepare(cfg: RunCfg, commit: str, data_hash: str) -> tuple[Path, Path | None]:
    """Create or reopen the run directory. Returns (directory, checkpoint to resume from or None)."""
    d = cfg.run_dir
    manifest = d / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["config_digest"] != cfg.digest():
            raise ConfigChanged(f"{d} was made with config {old['config_digest']}, this one is {cfg.digest()}")
        if old["data_hash"] != data_hash:
            raise ConfigChanged(f"{d} was made with data {old['data_hash']}, this data is {data_hash}")
        return d, latest_checkpoint(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=True))
    manifest.write_text(
        json.dumps({"config_digest": cfg.digest(), "git_commit": commit, "data_hash": data_hash}, indent=2)
    )
    return d, None


def latest_checkpoint(run_dir: Path) -> Path | None:
    """Newest `checkpoint-<step>` directory that finished writing (it has `trainer_state.json`)."""
    best: tuple[int, Path] | None = None
    for p in run_dir.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if m and (p / "trainer_state.json").exists() and (best is None or int(m[1]) > best[0]):
            best = (int(m[1]), p)
    return best[1] if best else None
