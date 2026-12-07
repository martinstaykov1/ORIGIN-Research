"""Bounded imagination: counterfactual rollouts of the learned world model.

Simulations are not evidence of truth.  Every imagined plan carries an
uncertainty estimate and is checked against reality after execution; the
executive uses the mismatch to revise the world model and memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class Rollout:
    actions: list[str] = field(default_factory=list)
    value: float = 0.0
    uncertainty: float = 0.0
    score: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


class RolloutPlanner:
    """Beam-search over imagined action sequences with an uncertainty penalty.

    dynamics(state, action) -> (next_state, uncertainty, info)
    reward(state, info) -> float
    actions(state) -> sequence of candidate actions
    """

    def __init__(self, max_depth: int = 3, branching: int = 4,
                 max_rollouts: int = 32, uncertainty_penalty: float = 0.5) -> None:
        self.max_depth = max_depth
        self.branching = branching
        self.max_rollouts = max_rollouts
        self.uncertainty_penalty = uncertainty_penalty
        self.rollouts_used = 0

    def plan(self, state: Any,
             dynamics: Callable[[Any, str], tuple[Any, float, dict[str, Any]]],
             reward: Callable[[Any, dict[str, Any]], float],
             actions: Callable[[Any], Sequence[str]],
             beam_width: int = 4) -> Rollout:
        self.rollouts_used = 0
        beam: list[Rollout] = [Rollout(actions=[], value=0.0, uncertainty=0.0,
                                      score=0.0, info={"state": state})]
        best = beam[0]
        for _depth in range(self.max_depth):
            candidates: list[Rollout] = []
            for node in beam:
                for action in list(actions(node.info["state"]))[: self.branching]:
                    if self.rollouts_used >= self.max_rollouts:
                        break
                    self.rollouts_used += 1
                    ns, unc, info = dynamics(node.info["state"], action)
                    r = reward(ns, info)
                    value = node.value + r
                    uncertainty = node.uncertainty + unc
                    score = value - self.uncertainty_penalty * uncertainty
                    candidates.append(Rollout(
                        actions=node.actions + [action], value=value,
                        uncertainty=uncertainty, score=score,
                        info={"state": ns, "last_info": info, "reward": r},
                    ))
            if not candidates:
                break
            candidates.sort(key=lambda r: r.score, reverse=True)
            beam = candidates[:beam_width]
            if beam[0].score > best.score:
                best = beam[0]
        return best
