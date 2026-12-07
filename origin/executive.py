"""Executive workspace: attention, goal decomposition, metacognition, curiosity,
planning budgets, action selection state and error correction.

The workspace is deliberately inspectable.  It does not contain world knowledge;
it coordinates the modules that do.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .config import BudgetConfig
from .memory import MemoryManager


@dataclass
class GoalState:
    clause: dict[str, str]
    status: str = "active"
    attempts: int = 0

    @property
    def label(self) -> str:
        return " ".join(f"{k}={v}" for k, v in self.clause.items())


class ExecutiveWorkspace:
    def __init__(self, budget: BudgetConfig, memory: MemoryManager | None,
                 ablations: set[str] | frozenset[str] = frozenset()) -> None:
        self.budget_cfg = budget
        self.memory = memory
        self.ablations = set(ablations)
        self.goals: list[GoalState] = []
        self.attention: list[dict[str, Any]] = []
        self.prediction_errors: deque[float] = deque(maxlen=50)
        self.confidence: float = 0.5
        self.surprise: float = 0.0
        self.spent = {"steps": 0, "rollouts": 0, "memory": 0, "updates": 0}
        self.reflections: list[dict[str, Any]] = []
        self.last_action: str | None = None
        self.action_history: list[str] = []
        self.mode: str = "explore"

    # -- goals ---------------------------------------------------------
    def set_goals(self, clauses: list[dict[str, str]]) -> None:
        self.goals = [GoalState(c) for c in clauses]
        self.attention = []
        if self.memory:
            self.memory.working.clear()
            for g in self.goals:
                self.memory.working.add(f"goal: {g.label}", salience=3.0, source="goal")

    def current(self) -> GoalState | None:
        for g in self.goals:
            if g.status == "active":
                return g
        return None

    def complete_current(self) -> None:
        g = self.current()
        if g:
            g.status = "done"

    def all_done(self) -> bool:
        return all(g.status == "done" for g in self.goals)

    # -- attention -----------------------------------------------------
    def update_attention(self, obs: dict[str, Any]) -> None:
        self.attention = list(obs.get("entities", []))[:12]
        if self.memory:
            for e in self.attention:
                label = f"{e.get('kind')} {e.get('color')} {e.get('state')}"
                self.memory.working.add(label, salience=1.2, source="perception")
            fb = obs.get("feedback")
            if fb:
                self.memory.working.add(f"feedback: {fb}", salience=1.5, source="feedback")

    def focus(self) -> str | None:
        if self.memory:
            return self.memory.working.focus()
        return self.attention[0].get("id") if self.attention else None

    # -- metacognition / error correction ------------------------------
    def record_prediction(self, predicted: float, actual: float, uncertainty: float = 0.0) -> float:
        err = abs(float(predicted) - float(actual))
        self.prediction_errors.append(err)
        if err > 0.5 + uncertainty:
            self.surprise += 1.0
            self.confidence = max(0.05, self.confidence * 0.85)
            if self.memory:
                self.memory.working.add(f"prediction error {err:.2f}", salience=2.5, source="metacognition")
        else:
            self.confidence = min(0.95, self.confidence + 0.02)
        return err

    def mean_error(self) -> float:
        return sum(self.prediction_errors) / len(self.prediction_errors) if self.prediction_errors else 0.0

    def estimate_confidence(self, evidence: float, uncertainty: float, path_len: int = 0) -> float:
        raw = 0.35 + 0.5 * evidence - 0.1 * uncertainty - 0.02 * path_len
        self.confidence = min(0.95, max(0.05, raw))
        return self.confidence

    # -- budgets -------------------------------------------------------
    def can_spend(self, key: str, n: int = 1) -> bool:
        limit = {"steps": self.budget_cfg.max_steps,
                 "rollouts": self.budget_cfg.max_plan_rollouts,
                 "memory": self.budget_cfg.max_memory_retrievals,
                 "updates": self.budget_cfg.max_world_model_updates}.get(key, 10**9)
        return self.spent.get(key, 0) + n <= limit

    def spend(self, key: str, n: int = 1) -> None:
        self.spent[key] = self.spent.get(key, 0) + n

    # -- reflection ----------------------------------------------------
    def reflect(self, obs: dict[str, Any], success: bool, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        reflection = {
            "success": success,
            "mean_prediction_error": self.mean_error(),
            "surprise": self.surprise,
            "confidence": self.confidence,
            "goals": [{"clause": g.clause, "status": g.status, "attempts": g.attempts} for g in self.goals],
            "actions": list(self.action_history[-20:]),
            "spent": dict(self.spent),
        }
        if extra:
            reflection.update(extra)
        self.reflections.append(reflection)
        if self.memory:
            self.memory.record(
                {"kind": "reflection", "success": success,
                 "goal": self.goals[0].clause if self.goals else {},
                 "error": self.mean_error()},
                provenance={"source": "executive", "t": self.memory.clock},
                outcome=1.0 if success else 0.0,
            )
            self.memory.consolidate()
        return reflection

    def note_action(self, action: str) -> None:
        self.last_action = action
        self.action_history.append(action)
        self.spend("steps")
