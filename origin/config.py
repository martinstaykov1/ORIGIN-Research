"""Configuration objects for ORIGIN v1.

All experiment knobs live here so that configs can be serialized next to raw
metrics and checkpoints for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Seed splits are frozen before tuning.  Only DEV seeds may be used for design
# decisions; HELD_OUT seeds are evaluated once and reported even when negative.
SEED_SPLITS: dict[str, list[int]] = {
    "train": [0, 1, 2, 3, 4],
    "dev": [100, 101],
    "heldout": [200, 201, 202, 203, 204],
}


@dataclass
class LMConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    max_len: int = 96
    dropout: float = 0.0
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    steps: int = 700
    eval_every: int = 100
    warmup: int = 40
    corpus_train: int = 12000
    corpus_dev: int = 1200
    corpus_test: int = 1200
    seed: int = 0


@dataclass
class MemoryConfig:
    episodic_capacity: int = 2000
    working_capacity: int = 7
    retrieval_k: int = 6
    consolidation_threshold: int = 3
    persist: bool = True


@dataclass
class WorldModelConfig:
    ensemble_size: int = 3
    hidden: int = 64
    lr: float = 1e-2
    batch_size: int = 32
    replay_capacity: int = 4000
    train_steps_per_update: int = 4


@dataclass
class PlannerConfig:
    max_depth: int = 3
    branching: int = 4
    max_rollouts: int = 32
    uncertainty_penalty: float = 0.5
    score_threshold: float = 0.5
    hazard_penalty: float = 1.5
    energy_penalty: float = 0.8


@dataclass
class BudgetConfig:
    max_steps: int = 80
    max_plan_rollouts: int = 32
    max_memory_retrievals: int = 8
    max_world_model_updates: int = 400


@dataclass
class ExperimentConfig:
    seeds: list[int] = field(default_factory=lambda: list(SEED_SPLITS["heldout"]))
    conditions: list[str] = field(default_factory=lambda: [
        "random", "reactive", "language_only", "origin",
        "origin_no_memory", "origin_no_imagination",
        "origin_no_world_model", "origin_no_online",
    ])
    worlds: list[str] = field(default_factory=lambda: [
        "gridnav", "relations", "causal", "multistep",
    ])
    max_steps: int = 80
    continual_phases: int = 4
    continual_tasks_per_phase: int = 2
    out_dir: str = "artifacts"


@dataclass
class OriginConfig:
    lm: LMConfig = field(default_factory=LMConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    seed_splits: dict[str, list[int]] = field(default_factory=lambda: json.loads(json.dumps(SEED_SPLITS)))
    lm_checkpoint: str = "artifacts/lm/checkpoint.pt"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "OriginConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            lm=LMConfig(**raw.get("lm", {})),
            memory=MemoryConfig(**raw.get("memory", {})),
            world_model=WorldModelConfig(**raw.get("world_model", {})),
            planner=PlannerConfig(**raw.get("planner", {})),
            budget=BudgetConfig(**raw.get("budget", {})),
            experiment=ExperimentConfig(**raw.get("experiment", {})),
            seed_splits=raw.get("seed_splits", json.loads(json.dumps(SEED_SPLITS))),
            lm_checkpoint=raw.get("lm_checkpoint", "artifacts/lm/checkpoint.pt"),
        )


def default_config() -> OriginConfig:
    return OriginConfig()
