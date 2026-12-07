"""Learned predictive world model with ensemble uncertainty and causal hypotheses.

The world model is trained online from the agent's own transitions (never from
evaluator state).  Uncertainty is epistemic (ensemble disagreement) and is used
by imagination and curiosity.  Causal hypotheses are Beta posteriors over
switch -> door effects, updated only through observed interventions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig
from .utils import set_seed


class _MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EnsembleWorldModel:
    """Ensemble of MLPs trained online on a replay buffer.

    task='regression' uses MSE (probabilities via sigmoid for [0,1] targets),
    task='bce' uses binary cross entropy for multi-label outcomes.
    """

    def __init__(self, input_dim: int, output_dim: int, cfg: WorldModelConfig,
                 task: str = "regression", seed: int = 0) -> None:
        self.cfg = cfg
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task = task
        self.members: list[_MLP] = []
        self.optims: list[torch.optim.Optimizer] = []
        for i in range(cfg.ensemble_size):
            set_seed(seed + i)
            m = _MLP(input_dim, output_dim, cfg.hidden)
            self.members.append(m)
            self.optims.append(torch.optim.Adam(m.parameters(), lr=cfg.lr))
        self.buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self.updates = 0
        self.loss_history: list[float] = []

    # -- data ---------------------------------------------------------
    def observe(self, x: np.ndarray, y: np.ndarray) -> None:
        self.buffer.append((np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)))
        if len(self.buffer) > self.cfg.replay_capacity:
            self.buffer.pop(0)

    def update(self, steps: int | None = None, replay: bool = True) -> float | None:
        if len(self.buffer) < 2:
            return None
        steps = steps or self.cfg.train_steps_per_update
        data = self.buffer if replay else self.buffer[-self.cfg.batch_size * 4:]
        xs = np.stack([d[0] for d in data])
        ys = np.stack([d[1] for d in data])
        last = None
        for _ in range(steps):
            idx = np.random.randint(0, len(xs), size=min(self.cfg.batch_size, len(xs)))
            xb = torch.from_numpy(xs[idx])
            yb = torch.from_numpy(ys[idx])
            for m, opt in zip(self.members, self.optims):
                m.train()
                pred = m(xb)
                if self.task == "bce":
                    loss = F.binary_cross_entropy_with_logits(pred, yb)
                else:
                    loss = F.mse_loss(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                last = float(loss.item())
        self.updates += 1
        if last is not None:
            self.loss_history.append(last)
        return last

    # -- inference ----------------------------------------------------
    @torch.no_grad()
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xb = torch.from_numpy(np.asarray(x, dtype=np.float32)[None])
        preds = []
        for m in self.members:
            m.eval()
            out = m(xb)[0].numpy()
            if self.task == "bce":
                out = 1.0 / (1.0 + np.exp(-out))
            preds.append(out)
        stacked = np.stack(preds)
        return stacked.mean(axis=0), stacked.var(axis=0)

    def uncertainty(self, x: np.ndarray) -> float:
        _, var = self.predict(x)
        return float(np.mean(var))

    # -- persistence --------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "members": [m.state_dict() for m in self.members],
            "input_dim": self.input_dim, "output_dim": self.output_dim,
            "task": self.task, "updates": self.updates,
            "loss_history": self.loss_history[-100:],
            "buffer": [(x.tolist(), y.tolist()) for x, y in self.buffer[-500:]],
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), p)

    @classmethod
    def load(cls, path: str | Path, cfg: WorldModelConfig, seed: int = 0) -> "EnsembleWorldModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        wm = cls(payload["input_dim"], payload["output_dim"], cfg, task=payload["task"], seed=seed)
        for m, sd in zip(wm.members, payload["members"]):
            m.load_state_dict(sd)
        wm.updates = payload.get("updates", 0)
        wm.loss_history = payload.get("loss_history", [])
        wm.buffer = [(np.asarray(x), np.asarray(y)) for x, y in payload.get("buffer", [])]
        return wm


class CausalHypotheses:
    """Beta-Bernoulli causal hypotheses for switch -> door effects.

    alpha[s,d] / (alpha[s,d]+beta[s,d]) is P(door d opens | switch s pressed).
    Only observed interventions update the posterior.  Entropy drives active
    experimentation; counterfactual predictions drive planning.
    """

    def __init__(self, n_switches: int, n_doors: int) -> None:
        self.n_switches = n_switches
        self.n_doors = n_doors
        self.alpha = np.ones((n_switches, n_doors), dtype=np.float64)
        self.beta = np.ones((n_switches, n_doors), dtype=np.float64)
        self.observations = 0

    def observe(self, switch: int, charges_before: np.ndarray, charges_after: np.ndarray,
                required: np.ndarray | None = None) -> None:
        self.observations += 1
        required = required if required is not None else np.ones(self.n_doors)
        for d in range(self.n_doors):
            if charges_before[d] >= required[d]:
                continue  # door already open: no information
            if charges_after[d] > charges_before[d]:
                self.alpha[switch, d] += 1.0
            else:
                self.beta[switch, d] += 1.0

    def prob(self, switch: int, door: int) -> float:
        a, b = self.alpha[switch, door], self.beta[switch, door]
        return float(a / (a + b))

    def entropy(self, switch: int, door: int) -> float:
        p = min(max(self.prob(switch, door), 1e-6), 1 - 1e-6)
        return float(-(p * math.log(p) + (1 - p) * math.log(1 - p)))

    def best_switch(self, door: int, exclude: set[int] | None = None) -> int | None:
        exclude = exclude or set()
        candidates = [s for s in range(self.n_switches) if s not in exclude]
        if not candidates:
            candidates = list(range(self.n_switches))
        return max(candidates, key=lambda s: self.prob(s, door))

    def most_uncertain(self, exclude: set[int] | None = None) -> int:
        exclude = exclude or set()
        candidates = [s for s in range(self.n_switches) if s not in exclude] or list(range(self.n_switches))
        return max(candidates, key=lambda s: float(np.mean([self.entropy(s, d) for d in range(self.n_doors)])))

    def counterfactual(self, switch: int, doors: np.ndarray) -> np.ndarray:
        out = doors.copy()
        for d in range(self.n_doors):
            if out[d] == 0 and self.prob(switch, d) >= 0.5:
                out[d] = 1
        return out

    def counterfactual_charge(self, switch: int, charges: np.ndarray, required: np.ndarray,
                              pressed: set[int] | None = None) -> np.ndarray:
        pressed = pressed or set()
        out = charges.astype(np.float64).copy()
        if switch in pressed:
            return out
        for d in range(self.n_doors):
            if out[d] < required[d] and self.prob(switch, d) >= 0.5:
                out[d] = min(required[d], out[d] + 1)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"alpha": self.alpha.tolist(), "beta": self.beta.tolist(),
                "n_switches": self.n_switches, "n_doors": self.n_doors,
                "observations": self.observations}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CausalHypotheses":
        h = cls(data["n_switches"], data["n_doors"])
        h.alpha = np.asarray(data["alpha"], dtype=np.float64)
        h.beta = np.asarray(data["beta"], dtype=np.float64)
        h.observations = data.get("observations", 0)
        return h
