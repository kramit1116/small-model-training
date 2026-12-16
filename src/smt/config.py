"""Run configuration: each training or evaluation run is one YAML file validated by these classes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]{1,63}$")]

TRAIN_LAYOUTS = ("ledger", "modern", "typewriter")  # checked against the vendored generator in tests
DEV_LAYOUT = "banner"
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DATA_SIZES = (500, 1000, 2000, 4000)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataCfg(Strict):
    version: Name = "v1"
    train_size: int = Field(default=2000, ge=50, le=20000)
    seed: int = 1
    train_layouts: tuple[str, ...] = TRAIN_LAYOUTS  # the dev layout is held out
    dev_layout: str = DEV_LAYOUT
    dev_size: int = Field(default=300, ge=20)
    constrained_decoding: bool = False  # evaluation only: JSON-schema grammar on or off

    @model_validator(mode="after")
    def _dev_layout_is_not_trained_on(self) -> DataCfg:
        if self.dev_layout in self.train_layouts:
            raise ValueError(f"dev layout {self.dev_layout!r} must not be a training layout")
        return self


class LoraCfg(Strict):
    rank: int = Field(default=16, ge=1, le=256)
    alpha: int | None = None  # defaults to 2 * rank
    dropout: float = Field(default=0.05, ge=0.0, lt=0.5)
    target_modules: tuple[str, ...] = DEFAULT_TARGETS

    @property
    def effective_alpha(self) -> int:
        return self.alpha if self.alpha is not None else 2 * self.rank


class SftCfg(Strict):
    learning_rate: float = Field(default=2e-4, gt=1e-7, lt=1e-2)
    epochs: float = Field(default=2.0, gt=0, le=20)
    per_device_batch: int = Field(default=4, ge=1, le=64)
    grad_accum: int = Field(default=4, ge=1, le=256)
    max_seq_len: int = Field(default=2048, ge=256, le=16384)
    warmup_ratio: float = Field(default=0.05, ge=0, le=0.5)
    save_every_steps: int = Field(default=100, ge=10)
    seed: int = 1
    fp16: bool = True  # T4 has no bf16


class DpoCfg(Strict):
    beta: float = Field(default=0.1, gt=0, le=2)
    learning_rate: float = Field(default=5e-6, gt=1e-8, lt=1e-3)
    epochs: float = Field(default=1.0, gt=0, le=10)
    invoices: int = Field(default=300, ge=20)  # first N training records that are sampled for pairs
    samples_per_invoice: int = Field(default=4, ge=2, le=16)
    temperature: float = Field(default=0.8, gt=0, le=2)
    max_pairs: int = Field(default=4000, ge=50)
    seed: int = 1


class RunCfg(Strict):
    name: Name
    kind: Literal["sft", "sft+dpo", "eval"] = "sft"
    base_model: str  # Hugging Face id; the revision is pinned in `base_revision`
    base_revision: str = Field(min_length=7)  # commit hash of the model repository
    data: DataCfg = Field(default_factory=DataCfg)
    lora: LoraCfg = Field(default_factory=LoraCfg)
    sft: SftCfg = Field(default_factory=SftCfg)
    dpo: DpoCfg | None = None
    output_dir: Path = Path("runs")

    @model_validator(mode="after")
    def _dpo_matches_kind(self) -> RunCfg:
        if self.kind == "sft+dpo" and self.dpo is None:
            raise ValueError("kind 'sft+dpo' needs a dpo section")
        if self.kind != "sft+dpo" and self.dpo is not None:
            raise ValueError(f"a dpo section is only valid for kind 'sft+dpo', not {self.kind!r}")
        return self

    def canonical(self) -> str:
        """Stable text of everything that changes the result, for hashing."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()[:16]

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.name


def load_config(path: Path) -> RunCfg:
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return RunCfg.model_validate(raw)
